# UAV inspection console

The FastAPI backend serves this browser application at `/uav/`. The live flight and building views use sample data. The media inspection view sends real photos and sampled video frames to the configured image endpoint.

| Module | Responsibility |
| --- | --- |
| [main.js](main.js) | Create the dashboard, persistence store, and upload controller for the page |
| [app.js](app.js) | Route between screens and coordinate simulation playback and review |
| [demo-data.js](demo-data.js) | Simulated capture metadata and sample detections |
| [photo-inspection.js](photo-inspection.js) | Inspect JPEG or PNG files and sampled MP4 or WebM frames, and render model overlays |
| [review-store.js](review-store.js) | Save sample detections and rejection labels in browser IndexedDB |
| [scan-view.js](scan-view.js) | Draw the building scene and place selectable defect pins |
| [assets/overlays.js](assets/overlays.js) | Reference overlay data and source attribution |
| [index.html](index.html) and [styles.css](styles.css) | Accessible controls, screen markup, and layout |

The inspection form's `action` selects the API endpoint. Its `data-max-frames` and `data-max-frame-edge` settings control video sampling and upload dimensions. By default the browser selects roughly one frame per second for short clips, with up to 60 frames and a 1920-pixel maximum edge. Use the frame picker to review the returned boxes and crack mask at a sampled timestamp.
