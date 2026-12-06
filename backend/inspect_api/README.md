# Inspection API package

| Module | Responsibility |
| --- | --- |
| [app.py](app.py) | Build the FastAPI application, handle uploads, and expose inspection results and reviews |
| [models.py](models.py) | Load and warm checkpoint-backed detector and segmenter adapters |
| [pipeline.py](pipeline.py) | Decode EXIF-corrected images, detect, batch ROIs, stitch masks, and encode output |
| [reviews.py](reviews.py) | Store detected defects, source assets and review decisions in SQLite |

Use `create_app(config, load)` to inject a model loader in applications or tests. The inspection pipeline accepts detector and segmenter callables. Detection coordinates and the stitched mask refer to the same resized image with padding removed.
