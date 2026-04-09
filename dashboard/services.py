import json
import uuid
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.models as tv_models
import torchvision.transforms as T
from albumentations import Compose, Normalize, Resize
from albumentations.pytorch import ToTensorV2
from django.conf import settings
from PIL import Image

import segmentation_models_pytorch as smp
import timm

try:
    from transformers import ViTConfig, ViTForImageClassification
except ImportError:
    ViTConfig = None
    ViTForImageClassification = None

try:
    import rasterio
except ImportError:
    rasterio = None


class PredictorError(RuntimeError):
    pass


class MissingArtifactError(PredictorError):
    pass


class MissingDependencyError(PredictorError):
    pass


@dataclass
class FloodPrediction:
    input_preview_path: Path
    flood_probability: float
    predicted_label: str


@dataclass
class HomeRoadPrediction:
    overlay_path: Path
    mask_path: Path
    stats: dict


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _normalize_band(band: np.ndarray) -> np.ndarray:
    band = np.nan_to_num(band.astype(np.float32), nan=0.0)
    lo = float(np.nanpercentile(band, 2))
    hi = float(np.nanpercentile(band, 98))
    if hi <= lo:
        lo = float(np.min(band))
        hi = float(np.max(band))
    if hi <= lo:
        return np.zeros_like(band, dtype=np.uint8)
    stretched = np.clip((band - lo) / (hi - lo), 0.0, 1.0)
    return (stretched * 255.0).astype(np.uint8)


def _save_rgb_preview(rgb_image: np.ndarray, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb_image).save(output_path)
    return output_path


def _build_binary_model(architecture: str) -> torch.nn.Module:
    if architecture == "resnet50":
        model = tv_models.resnet50(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, 2)
        return model
    if architecture == "densenet121":
        model = tv_models.densenet121(weights=None)
        model.classifier = torch.nn.Linear(model.classifier.in_features, 2)
        return model
    if architecture == "efficientnet_b0":
        return timm.create_model("efficientnet_b0", pretrained=False, num_classes=2)
    if architecture == "vit_b16":
        if ViTConfig is None or ViTForImageClassification is None:
            raise MissingDependencyError(
                "transformers is not installed. Install requirements first."
            )
        config = ViTConfig(
            image_size=224,
            patch_size=16,
            num_channels=3,
            num_labels=2,
        )
        return ViTForImageClassification(config)
    raise PredictorError(f"Unsupported flood model architecture: {architecture}")


class FloodPredictor:
    def __init__(self) -> None:
        self.config = settings.FLOOD_MODEL
        self.device = _device()
        self.model = self._load_model()
        input_size = int(self.config.get("input_size", 224))
        self.transform = T.Compose(
            [
                T.Resize((input_size, input_size)),
                T.ToTensor(),
                T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

    def _load_model(self) -> torch.nn.Module:
        checkpoint = Path(self.config["checkpoint"])
        if not checkpoint.exists():
            raise MissingArtifactError(
                "Flood model checkpoint not found. Put the file at "
                f"{checkpoint}."
            )
        model = _build_binary_model(str(self.config["architecture"]))
        state_dict = torch.load(checkpoint, map_location=self.device)
        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()
        return model

    def _read_tif_as_rgb(self, image_path: Path) -> np.ndarray:
        if rasterio is None:
            raise MissingDependencyError(
                "rasterio is not installed. Install requirements first."
            )
        with rasterio.open(image_path) as src:
            count = src.count
            if count >= 4:
                indices = [4, 3, 2]
            elif count >= 3:
                indices = [1, 2, 3]
            else:
                band = _normalize_band(src.read(1))
                band = cv2.medianBlur(band, 5)
                return np.stack([band, band, band], axis=-1)
            channels = [_normalize_band(src.read(index)) for index in indices]
            return np.stack(channels, axis=-1)

    def predict(
        self,
        image_path: Path,
        output_dir: Path,
        threshold: float | None = None,
    ) -> FloodPrediction:
        rgb = self._read_tif_as_rgb(image_path)
        preview_path = _save_rgb_preview(rgb, output_dir / "preview.png")
        image = Image.fromarray(rgb)
        tensor = self.transform(image).unsqueeze(0).to(self.device)

        threshold = (
            float(threshold)
            if threshold is not None
            else float(self.config.get("threshold", 0.5))
        )

        with torch.inference_mode():
            logits = self.model(tensor)
            if hasattr(logits, "logits"):
                logits = logits.logits
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        flood_probability = float(probs[1])
        predicted_label = "Yes" if flood_probability >= threshold else "No"
        return FloodPrediction(
            input_preview_path=preview_path,
            flood_probability=flood_probability,
            predicted_label=predicted_label,
        )


class HomeRoadPredictor:
    class_map = {"background": 0, "home": 1, "road": 2}
    class_colors = {
        0: (0, 0, 0),
        1: (255, 0, 0),
        2: (0, 255, 255),
    }
    road_thickness = 12

    def __init__(self) -> None:
        self.config = self._load_config()
        self.device = _device()
        self.input_size = int(self.config.get("input_size", 256))
        self.tile = int(settings.HOME_ROAD_MODEL.get("tile", self.input_size))
        self.stride = int(settings.HOME_ROAD_MODEL.get("stride", self.input_size))
        self.num_classes = int(self.config.get("num_classes", 3))
        self.model = self._load_model()

    def _load_config(self) -> dict:
        config_path = Path(settings.HOME_ROAD_MODEL["config"])
        defaults = {
            "encoder": "resnet18",
            "num_classes": 3,
            "input_size": 256,
            "class_map": self.class_map,
            "road_thickness_used_for_mask": self.road_thickness,
        }
        if config_path.exists():
            with config_path.open("r", encoding="utf-8") as handle:
                defaults.update(json.load(handle))
        return defaults

    def _load_model(self) -> torch.nn.Module:
        checkpoint = Path(settings.HOME_ROAD_MODEL["checkpoint"])
        if not checkpoint.exists():
            raise MissingArtifactError(
                "Home-road model checkpoint not found. Put the file at "
                f"{checkpoint}."
            )
        model = smp.Unet(
            encoder_name=str(self.config.get("encoder", "resnet18")),
            encoder_weights=None,
            in_channels=3,
            classes=self.num_classes,
            activation=None,
        )
        state_dict = torch.load(checkpoint, map_location=self.device)
        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()
        return model

    def _mask_to_color(self, mask: np.ndarray) -> np.ndarray:
        color = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
        for class_id, rgb in self.class_colors.items():
            color[mask == class_id] = rgb
        return color

    def _quick_overlay(self, img_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        color = self._mask_to_color(mask)
        return cv2.addWeighted(img_rgb, 0.65, color, 0.35, 0)

    def _preprocess(self, img_rgb: np.ndarray, target_size: int) -> torch.Tensor:
        tf = Compose(
            [
                Resize(target_size, target_size, interpolation=cv2.INTER_LINEAR),
                Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ]
        )
        return tf(image=img_rgb)["image"]

    def _predict_mask(self, image_path: Path) -> tuple[np.ndarray, np.ndarray]:
        img_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise PredictorError(f"Cannot read image: {image_path}")

        img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        height, width = img.shape[:2]

        target_h = max(height, self.tile)
        target_w = max(width, self.tile)
        if (target_h - self.tile) % self.stride != 0:
            target_h += self.stride - ((target_h - self.tile) % self.stride)
        if (target_w - self.tile) % self.stride != 0:
            target_w += self.stride - ((target_w - self.tile) % self.stride)

        pad_h = target_h - height
        pad_w = target_w - width
        padded = cv2.copyMakeBorder(
            img, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101
        )

        probs_sum = np.zeros((self.num_classes, target_h, target_w), dtype=np.float32)
        count_map = np.zeros((target_h, target_w), dtype=np.float32)

        with torch.inference_mode():
            for y in range(0, target_h - self.tile + 1, self.stride):
                for x in range(0, target_w - self.tile + 1, self.stride):
                    crop = padded[y : y + self.tile, x : x + self.tile]
                    inp = self._preprocess(crop, self.input_size).unsqueeze(0).to(
                        self.device
                    )
                    logits = self.model(inp)
                    prob = torch.softmax(logits, dim=1)[0].cpu().numpy()

                    if prob.shape[1] != self.tile or prob.shape[2] != self.tile:
                        resized = np.zeros(
                            (self.num_classes, self.tile, self.tile), dtype=np.float32
                        )
                        for class_id in range(self.num_classes):
                            resized[class_id] = cv2.resize(
                                prob[class_id],
                                (self.tile, self.tile),
                                interpolation=cv2.INTER_LINEAR,
                            )
                        prob = resized

                    probs_sum[:, y : y + self.tile, x : x + self.tile] += prob
                    count_map[y : y + self.tile, x : x + self.tile] += 1.0

        probs_avg = probs_sum / np.maximum(count_map, 1e-6)
        pred_padded = np.argmax(probs_avg, axis=0).astype(np.uint8)
        return img, pred_padded[:height, :width]

    def _estimate_stats(self, pred_mask: np.ndarray) -> dict:
        home_bin = (pred_mask == self.class_map["home"]).astype(np.uint8)
        road_bin = (pred_mask == self.class_map["road"]).astype(np.uint8)

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
            home_bin, connectivity=8
        )
        home_count = 0
        for index in range(1, num_labels):
            if stats[index, cv2.CC_STAT_AREA] >= 40:
                home_count += 1

        road_pixels = int(road_bin.sum())
        total_pixels = int(pred_mask.size)
        road_ratio = road_pixels / max(1, total_pixels)

        road_components, _, road_stats, _ = cv2.connectedComponentsWithStats(
            road_bin, connectivity=8
        )
        road_segments = 0
        for index in range(1, road_components):
            if road_stats[index, cv2.CC_STAT_AREA] >= 20:
                road_segments += 1

        road_length_proxy = road_pixels / max(1.0, float(self.road_thickness))
        return {
            "home_count": int(home_count),
            "road_pixels": road_pixels,
            "road_ratio": float(road_ratio),
            "road_ratio_percent": float(road_ratio * 100.0),
            "road_connected_segments": int(road_segments),
            "road_length_proxy": float(road_length_proxy),
        }

    def predict(self, image_path: Path, output_dir: Path) -> HomeRoadPrediction:
        output_dir.mkdir(parents=True, exist_ok=True)
        img_rgb, pred_mask = self._predict_mask(image_path)
        overlay = self._quick_overlay(img_rgb, pred_mask)

        mask_path = output_dir / "pred_mask.png"
        overlay_path = output_dir / "overlay.jpg"
        cv2.imwrite(str(mask_path), pred_mask)
        cv2.imwrite(str(overlay_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

        return HomeRoadPrediction(
            overlay_path=overlay_path,
            mask_path=mask_path,
            stats=self._estimate_stats(pred_mask),
        )


@lru_cache(maxsize=1)
def get_flood_predictor() -> FloodPredictor:
    return FloodPredictor()


@lru_cache(maxsize=1)
def get_home_road_predictor() -> HomeRoadPredictor:
    return HomeRoadPredictor()


def build_status_summary() -> dict:
    flood_checkpoint = Path(settings.FLOOD_MODEL["checkpoint"])
    home_checkpoint = Path(settings.HOME_ROAD_MODEL["checkpoint"])
    home_config = Path(settings.HOME_ROAD_MODEL["config"])
    return {
        "flood": {
            "architecture": settings.FLOOD_MODEL["architecture"],
            "checkpoint": flood_checkpoint,
            "checkpoint_exists": flood_checkpoint.exists(),
            "rasterio_installed": rasterio is not None,
            "transformers_installed": ViTForImageClassification is not None,
        },
        "home_road": {
            "checkpoint": home_checkpoint,
            "checkpoint_exists": home_checkpoint.exists(),
            "config": home_config,
            "config_exists": home_config.exists(),
        },
    }


def unique_result_dir(prefix: str) -> Path:
    result_dir = settings.MEDIA_ROOT / "results" / prefix / uuid.uuid4().hex
    result_dir.mkdir(parents=True, exist_ok=True)
    return result_dir


def media_url_for(path: Path) -> str:
    rel_path = path.relative_to(settings.MEDIA_ROOT)
    return settings.MEDIA_URL + str(rel_path).replace("\\", "/")
