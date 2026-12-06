# Local UAV console with Raspberry Pi 3 inference

The web console runs directly on the host at `127.0.0.1:8000`. It forwards inspection and review requests to a Docker container on `127.0.0.1:8001`. The container runs ARM64 Linux userspace through QEMU with a Cortex-A53 CPU model, a four-CPU limit, and 1 GiB of RAM. The profile approximates the Raspberry Pi 3 Model B compute resources and uses the Docker host's Linux kernel.

## Model files

Place the checkpoints under `backend/models/` or set `SDD_PI_MODELS_DIR` to a directory with the same structure. The container mounts the directory read-only.

| Destination | Checkpoint used in the local deployment |
| --- | --- |
| `detector/best.pt` | `artifacts/detection/cubit-det-yolo11n-960-bf16/weights/best.pt` |
| `yolo-seg/best.pt` | `artifacts/yolo11n_seg_512_3class_after_crop_best.pt` |
| `cnn/best.pt` | `artifacts/cubit_cnn_depthwise_kd_hybrid_e55_100e/checkpoints/best.pt` |
| `cnn/resolved.yaml` | `artifacts/cubit_cnn_depthwise_kd_hybrid_e55_100e/resolved.yaml` |

The Pi profile enables 960 · Quality and Full HD · Quality with the YOLO segmenter, plus 960 · Fast with the CNN checkpoint and resolved configuration.

## Start locally

Run these commands from the repository root on an x86-64 machine with Docker in Linux container mode and Python installed.

```powershell
docker compose -f compose.pi3.yaml up --build -d
python deploy/serve_web.py
```

Open [API health](http://127.0.0.1:8000/api/v1/health) to see which model presets have loaded. Use `docker compose -f compose.pi3.yaml logs inference` to see startup errors. To use a different inference port, set `SDD_PI3_PORT` for Compose and pass that same port as `--api-port` to the web server. `--port` changes the web server port.

## Inspect and review

1. Open [Inspect media](http://127.0.0.1:8000/uav/#inspect), choose a JPEG, PNG, MP4, or WebM file and a preset, and run the inspection. The browser sends sampled frames for video files.
2. The server fits the source image within the selected preset while keeping its aspect ratio. For example, the Full HD preset resizes a 3840 × 2160 source to a 1920 × 1080 working image, then pads the detector input to 1920 × 1088 for its stride. The detector identifies crack, spalling, and moisture boxes. The pipeline crops crack regions from the working image, segments the crops at 512 × 512, and stitches the masks into the working image.
3. SQLite stores every detection, including box-only detections, with the working image and any crack mask. The API reports the original dimensions separately.
4. Select a detection or open [Saved defects](http://127.0.0.1:8000/uav/#defects). Review the photo, crop, and available mask, then save a status and an optional note.

SQLite lives at `/var/lib/inspect/reviews.sqlite3` on the Compose `reviews` volume. The volume keeps results and reviews across container restarts and rebuilds.
