# Inspection backend

FastAPI serves the UAV console and runs a detector followed by a crack segmenter on the detected ROIs. Install the Python package and backend dependencies from the repository root.

```bash
python -m pip install -e . -r backend/requirements.txt
python -m uvicorn inspect_api.app:app --app-dir backend --host 127.0.0.1 --port 8000
```

## Configuration and checkpoints

Edit [config.yaml](config.yaml) or set `SDD_BACKEND_CONFIG` to the path of another YAML file. Weight paths are relative to that file. The default locations are under the ignored `backend/models/` directory.

| Component | Default files |
| --- | --- |
| Three-class YOLO detector | `detector/best.pt` |
| YOLO crack segmenter | `yolo-seg/best.pt` |
| CNN crack segmenter | `cnn/best.pt` and `cnn/resolved.yaml` |

Set the GPU index or `cpu` in `device`. Configure upload size, retained results, CORS, ROI geometry and batch size in the same YAML. Match the ROI size to the segmenter checkpoint. `detector.options` allows Ultralytics settings such as confidence, IoU, and maximum detections.

## API

| Route | Behavior |
| --- | --- |
| `GET /api/v1/health` | Returns readiness for each preset and model loading errors |
| `POST /api/v1/inspect` | Takes multipart `image` (JPEG or PNG) and optional `preset` |
| `GET /api/v1/results/{id}/image` | Returns the EXIF-corrected input image |
| `GET /api/v1/results/{id}/crack-mask.png` | Returns the 8-bit mask with 0 for background and 255 for crack |

The presets are `demo_960_quality` (default, YOLO), `demo_960_fast` (CNN), and `demo_fhd_quality` (YOLO). A preset returns HTTP 503 until its models load. Images and masks expire when the in-memory result store evicts them or the server restarts.

```bash
curl -F "image=@inspection.jpg" -F "preset=demo_960_quality" http://127.0.0.1:8000/api/v1/inspect
python -m pytest backend/tests
```

Open [Inspect media](http://127.0.0.1:8000/uav/#inspect) for photo or video inspection, or see the [API package](inspect_api/README.md) for its module contracts.
