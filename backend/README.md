# Inspection backend

FastAPI serves the UAV console and runs a detector followed by a crack segmenter on the detected ROIs. The backend corrects EXIF orientation and fits the image within the selected preset without stretching or upscaling. The detector receives a normalized RGB tensor with centered padding. Crops, masks and saved review images use the visible processed image. Install the Python package and backend dependencies from the repository root.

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

Set the GPU index or `cpu` in `device`. Configure upload size, the in-memory result limit, CORS, ROI geometry and batch size in the same YAML. Match the ROI size to the segmenter checkpoint. `detector.options` allows Ultralytics settings such as confidence, IoU, and maximum detections. `review_db` sets the SQLite path relative to the YAML file. The `SDD_REVIEW_DB` environment variable overrides it.

## API

| Route | Behavior |
| --- | --- |
| `GET /api/v1/health` | Returns readiness for each preset and model loading errors |
| `POST /api/v1/inspect` | Takes multipart `image` (JPEG or PNG) and optional `preset` |
| `GET /api/v1/results/{id}/image` | Returns the resized, EXIF-corrected image used for crops and review |
| `GET /api/v1/results/{id}/crack-mask.png` | Returns the 8-bit mask with 0 for background and 255 for crack |
| `GET /api/v1/defects` | Lists saved defects, newest first, with optional `limit` and `before` cursor |
| `GET /api/v1/defects/{id}` | Returns one defect with its source image, detection geometry, mask and review |
| `PATCH /api/v1/defects/{id}` | Saves `status` as `pending`, `confirmed` or `rejected`, with an optional `note` up to 1,000 characters |

The presets are `demo_960_quality` (default, YOLO), `demo_960_fast` (CNN), and `demo_fhd_quality` (YOLO). Use `enabled_presets` to limit model warm-up and available inference presets. A preset returns HTTP 503 if it is disabled or its models fail to load. When a SQLite path is configured, inspections with detections save the processed image and mask alongside the defects. `POST /api/v1/inspect` includes a `defect_id` for each saved detection. Images for inspections without detections stay in the in-memory result store until eviction or restart.

The 960 presets fit the visible image within 960 × 960. Full HD fits within 1920 × 1080 and pads the detector tensor to 1920 × 1088 for stride 32. The response reports the pre-resize dimensions in `source_image`, the output dimensions in `image`, and the resize duration in `timing_ms.resize`.

```bash
curl -F "image=@inspection.jpg" -F "preset=demo_960_quality" http://127.0.0.1:8000/api/v1/inspect
python -m pytest backend/tests
```

Open [Inspect media](http://127.0.0.1:8000/uav/#inspect) for photo or video inspection, or see the [API package](inspect_api/README.md) for its module contracts.
