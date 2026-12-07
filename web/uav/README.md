# UAV inspection console

The FastAPI backend serves this browser application at `/uav/`. Live inspection sends frames from the computer camera to the inspection API. Building analysis shows saved defect captures. Inspect media accepts uploaded photos and videos.

| Module | Responsibility |
| --- | --- |
| [main.js](main.js) | Connect the camera, capture history, and media inspection |
| [app.js](app.js) | Route between screens and display saved captures |
| [live-camera.js](live-camera.js) | Inspect webcam frames and save annotated captures |
| [photo-inspection.js](photo-inspection.js) | Inspect JPEG or PNG files and sampled MP4 or WebM frames, and render model overlays |
| [review-store.js](review-store.js) | Keep the 30 most recent camera captures in browser IndexedDB |
| [index.html](index.html) and [styles.css](styles.css) | Accessible controls, screen markup, and layout |

Open `/uav/#live` on localhost or HTTPS, choose **Start camera**, and allow access. The page automatically saves a frame when it detects a new set of defect types. Choose **Save capture** to save another frame with detections. Switching away from Live inspection stops the camera.

Open `/uav/#settings` to choose one backend, model preset and minimum detection confidence for live camera, photo and video inspection. Settings are saved in this browser. Leave the backend URL blank to use the current origin. Set `SDD_RUNTIME_PROFILE` to `pi3`, `pi4`, `pi5` or `local` when starting each backend. Use `backend/config.pi.yaml` for the ONNX CPU backend and `backend/config.yaml` for the local backend. The Pi profiles use the same baseline YAML, with CPU affinity IDs adjusted on the server if needed. For a backend on a different origin, allow the web app origin in its `cors_origins` and use an HTTPS backend when the app is served over HTTPS.

The inspection form's `action` selects the API endpoint. Its `data-max-frames` and `data-max-frame-edge` settings control video sampling and upload dimensions. By default the browser selects roughly one frame per second for short clips, with up to 60 frames and a 1920-pixel maximum edge. Use the frame picker to review the returned boxes and crack mask at a sampled timestamp.
