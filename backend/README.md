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

## Raspberry Pi CPU profile

Use [config.pi.yaml](config.pi.yaml) on 64-bit Linux. Install the CPU requirements in a Python environment with an available ARM64 ONNX Runtime wheel. The profile defaults to `demo_960_fast` and needs these files under `backend/models/`.

| File | Model contract |
| --- | --- |
| `detector/960x544-int8.onnx` | YOLO11n detector with 3 classes, INT8 convolutions and fixed float input `[1, 3, 544, 960]` |
| `cnn/fp32.onnx` | CNN with one crack logit per pixel of each 512×512 crop |
| `cnn/resolved.yaml` | The CNN checkpoint's RGB normalization |

```bash
python -m pip install -r backend/requirements-pi.txt
PYTHONPATH=src SDD_BACKEND_CONFIG=backend/config.pi.yaml OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m uvicorn inspect_api.app:app --app-dir backend --host 0.0.0.0 --port 8000
```

Use one Uvicorn worker. `cpu_affinity` assigns Linux CPU IDs to the detector, CNN, and image processing. The default pins ONNX Runtime's single calling thread to CPU 0 for detection and CPU 1 for segmentation. The processing worker and OpenCV can use CPUs 2 and 3 for image decode, letterboxing, crop, mask assembly, and encoding. Set the IDs to match the CPUs available to the process if a container or service restricts its CPU set. `GET /api/v1/health` reports the verified affinity masks.

## API

| Route | Behavior |
| --- | --- |
| `GET /api/v1/health` | Returns readiness for each preset and model loading errors |
| `POST /api/v1/inspect` | Takes multipart `image` (JPEG or PNG), optional `preset`, and optional `include_image` (defaults to `true`) |
| `GET /api/v1/results/{id}/image` | Returns the EXIF-corrected input image |
| `GET /api/v1/results/{id}/crack-mask.png` | Returns the 8-bit mask with 0 for background and 255 for crack |

The presets are `demo_960_quality` (default, YOLO), `demo_960_fast` (CNN), and `demo_fhd_quality` (YOLO). A preset returns HTTP 503 until its models load. Images and masks expire when the in-memory result store evicts them or the server restarts.

Clients that already keep the input frame can send `include_image=false` to skip encoding the result image. They receive `image.width`, `image.height`, and `image.url: null` alongside the normal detections and crack mask.

On CUDA, startup warms every configured ROI batch size and can take longer than CPU startup. Requests reuse the worker that warmed the models so CUDA convolution plans are available on the first request for each batch size.

```bash
curl -F "image=@inspection.jpg" -F "preset=demo_960_quality" http://127.0.0.1:8000/api/v1/inspect
python -m pytest backend/tests
```

Open [Inspect media](http://127.0.0.1:8000/uav/#inspect) for photo or video inspection, or see the [API package](inspect_api/README.md) for its module contracts.
