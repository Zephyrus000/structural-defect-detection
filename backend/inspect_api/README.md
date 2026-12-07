# Inspection API package

| Module | Responsibility |
| --- | --- |
| [app.py](app.py) | Build the FastAPI application, handle uploads, and give one request ID to the result image and mask |
| [models.py](models.py) | Load and warm checkpoint-backed detector and segmenter adapters |
| [onnx_cpu.py](onnx_cpu.py) | Pin Linux workers and run the ONNX detector and CNN, keeping tensor preparation and postprocessing on the image worker |
| [pipeline.py](pipeline.py) | Decode EXIF-corrected images, detect, batch ROIs, stitch masks, and encode output |

Use `create_app(config, load)` to inject a model loader in applications or tests. The inspection pipeline accepts detector and segmenter callables. Detection coordinates and the stitched mask refer to the same decoded image.
