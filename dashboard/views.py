from pathlib import Path

from django.conf import settings
from django.core.files.storage import FileSystemStorage
from django.shortcuts import render

from .forms import FloodUploadForm, HomeRoadUploadForm
from .services import (
    PredictorError,
    build_status_summary,
    get_flood_predictor,
    get_home_road_predictor,
    media_url_for,
    unique_result_dir,
)


RESULT_HISTORY_LIMIT = 6


def _save_uploaded_file(file_obj, bucket: str) -> Path:
    target_dir = settings.MEDIA_ROOT / "uploads" / bucket
    storage = FileSystemStorage(location=target_dir)
    filename = storage.save(file_obj.name, file_obj)
    return target_dir / filename


def _history_key(name: str) -> str:
    return f"dashboard_{name}_history"


def _load_history(request, name: str) -> list[dict]:
    return list(request.session.get(_history_key(name), []))


def _store_history(request, name: str, entry: dict) -> list[dict]:
    history = [entry, *_load_history(request, name)]
    request.session[_history_key(name)] = history[:RESULT_HISTORY_LIMIT]
    return request.session[_history_key(name)]


def index(request):
    flood_form = FloodUploadForm(initial={"threshold": settings.FLOOD_MODEL["threshold"]})
    home_form = HomeRoadUploadForm()
    flood_history = _load_history(request, "flood")
    home_history = _load_history(request, "home_road")
    flood_result = flood_history[0] if flood_history else None
    home_result = home_history[0] if home_history else None
    flood_error = None
    home_error = None

    if request.method == "POST":
        action = request.POST.get("action")

        if action == "flood":
            flood_form = FloodUploadForm(request.POST, request.FILES)
            if flood_form.is_valid():
                uploaded_path = _save_uploaded_file(
                    flood_form.cleaned_data["image"], "flood"
                )
                threshold = flood_form.cleaned_data.get("threshold")
                try:
                    result_dir = unique_result_dir("flood")
                    prediction = get_flood_predictor().predict(
                        uploaded_path,
                        result_dir,
                        threshold=threshold,
                    )
                    flood_result = {
                        "preview_url": media_url_for(prediction.input_preview_path),
                        "predicted_label": prediction.predicted_label,
                        "flood_probability": round(prediction.flood_probability, 4),
                        "non_flood_probability": round(
                            1.0 - prediction.flood_probability, 4
                        ),
                        "filename": uploaded_path.name,
                    }
                    flood_history = _store_history(request, "flood", flood_result)
                    flood_form = FloodUploadForm(
                        initial={
                            "threshold": (
                                threshold
                                if threshold is not None
                                else settings.FLOOD_MODEL["threshold"]
                            )
                        }
                    )
                except PredictorError as exc:
                    flood_error = str(exc)
            else:
                flood_error = "Please upload one valid TIFF file."

        if action == "home_road":
            home_form = HomeRoadUploadForm(request.POST, request.FILES)
            if home_form.is_valid():
                uploaded_path = _save_uploaded_file(
                    home_form.cleaned_data["image"], "home_road"
                )
                try:
                    result_dir = unique_result_dir("home_road")
                    prediction = get_home_road_predictor().predict(uploaded_path, result_dir)
                    home_result = {
                        "input_url": settings.MEDIA_URL
                        + f"uploads/home_road/{uploaded_path.name}",
                        "overlay_url": media_url_for(prediction.overlay_path),
                        "mask_url": media_url_for(prediction.mask_path),
                        "stats": prediction.stats,
                        "filename": uploaded_path.name,
                    }
                    home_history = _store_history(
                        request, "home_road", home_result
                    )
                    home_form = HomeRoadUploadForm()
                except PredictorError as exc:
                    home_error = str(exc)
            else:
                home_error = "Please upload one valid JPG, JPEG, or PNG image."

    context = {
        "flood_form": flood_form,
        "home_form": home_form,
        "flood_result": flood_result,
        "home_result": home_result,
        "flood_error": flood_error,
        "home_error": home_error,
        "flood_previous_results": flood_history[1:],
        "home_previous_results": home_history[1:],
        "status": build_status_summary(),
    }
    return render(request, "dashboard/index.html", context)
