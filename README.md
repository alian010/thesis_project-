# Flood Dashboard

This project adds a local Django dashboard with two separate model panels:

- Flood detection from one TIFF image
- Home-road analysis from one JPG or PNG image

## Local Run

1. Install dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

2. Put model artifacts in these paths:

- `artifacts/flood/resnet_model_checkpoint.pth`
- `artifacts/home_road/final_model_weights.pth`
- `artifacts/home_road/inference_config.json`

3. Run migrations:

```powershell
.\.venv\Scripts\python.exe manage.py migrate
```

4. Start the server:

```powershell
.\.venv\Scripts\python.exe manage.py runserver
```

5. Open:

```text
http://127.0.0.1:8000/
```

## Notes

- The dashboard will still open if checkpoints are missing, but prediction panels will show a clear error until you copy the weight files locally.
- Flood inference expects TIFF input.
- Home-road inference expects JPG, JPEG, or PNG input.

