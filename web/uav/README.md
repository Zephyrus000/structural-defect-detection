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

The inspection form's `action` selects the API endpoint. Its `data-max-frames` and `data-max-frame-edge` settings control video sampling and upload dimensions. By default the browser selects roughly one frame per second for short clips, with up to 60 frames and a 1920-pixel maximum edge. Use the frame picker to review the returned boxes and crack mask at a sampled timestamp.
