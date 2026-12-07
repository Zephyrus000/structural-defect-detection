"""Serve the inspection API and UAV console with FastAPI.

POST /api/v1/inspect            multipart: image (JPEG/PNG), preset (optional)
GET  /api/v1/health             model readiness
GET  /api/v1/results/{id}/image            EXIF-corrected image the detector saw
GET  /api/v1/results/{id}/crack-mask.png   8-bit mask, 0 background / 255 crack

Run:  uvicorn inspect_api.app:app --app-dir backend --host 0.0.0.0 --port 8000
Config path: env SDD_BACKEND_CONFIG (default backend/config.yaml).
"""
from __future__ import annotations

import asyncio
import os
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from . import pipeline
from .pipeline import DEFAULT_GEOMETRY, DEFAULT_PRESET, PRESETS, InputError, InspectionGeometry

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


def error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


class ResultStore:
    """Last N results in memory, so image and mask URLs of one request_id stay consistent."""

    def __init__(self, keep: int):
        self.keep, self.items, self.lock = keep, OrderedDict(), threading.Lock()

    def put(self, request_id: str, entry: dict):
        with self.lock:
            self.items[request_id] = entry
            while len(self.items) > self.keep:
                self.items.popitem(last=False)

    def get(self, request_id: str):
        with self.lock:
            return self.items.get(request_id)


def create_app(config: dict | None = None, load: Callable | None = None) -> FastAPI:
    """`config` defaults to the YAML file; `load(config) -> Service` defaults to models.load_service
    (tests pass fakes)."""
    if config is None:
        from .models import load_config
        config = load_config(Path(os.environ.get("SDD_BACKEND_CONFIG", DEFAULT_CONFIG)))
    if load is None:
        from .models import load_service as load
    limit = int(float(config.get("max_upload_mb", 25)) * 1024 * 1024)
    geometry = InspectionGeometry.from_config(config)
    default_preset = config.get("default_preset", DEFAULT_PRESET)
    presets = PRESETS
    if default_preset not in presets:
        raise ValueError(f"unknown default preset {default_preset}")
    affinity = config.get("cpu_affinity")
    profile = os.environ.get("SDD_RUNTIME_PROFILE", config.get("runtime_profile", "local"))
    if profile not in {"pi3", "pi4", "pi5", "local"}:
        raise ValueError(f"unknown runtime profile {profile}")
    if profile != "local" and config.get("device") != "cpu":
        raise ValueError("Raspberry Pi profiles require device: cpu")
    min_confidence = float(config.get("detector", {}).get("options", {}).get("conf", 0.25))
    if affinity is not None:
        if config.get("device") != "cpu" or presets[default_preset].segmenter != "cnn":
            raise ValueError("cpu_affinity requires device: cpu and a CNN default preset")
        detector_hw = tuple(config["detector"]["input_hw"])
        if len(detector_hw) != 2 or any(type(size) is not int or size <= 0 or size % 32 for size in detector_hw):
            raise ValueError("detector.input_hw must contain height and width as positive multiples of 32")
        presets = PRESETS | {default_preset: replace(PRESETS[default_preset], detector_hw=detector_hw)}
    state = {"service": None, "store": ResultStore(int(config.get("results_kept", 32)))}

    @asynccontextmanager
    async def lifespan(_app):
        if affinity is not None:
            from .onnx_cpu import cpu_workers, load_cpu_service

            with cpu_workers(affinity) as workers:
                state["service"] = await asyncio.get_running_loop().run_in_executor(
                    workers.processing, load_cpu_service, config, geometry, workers, detector_hw,
                )
                state["processing"] = workers.processing
                state["cpu_affinity"] = workers.affinity
                yield
            return
        # CUDA convolution plans are cached per thread. Keep warm-up and inference together.
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="inspection-models") as executor:
            state["service"] = await asyncio.get_running_loop().run_in_executor(executor, load, config)
            state["inference"] = executor
            yield

    app = FastAPI(title="Structural defect inspection", version="1.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=config.get("cors_origins", ["*"]),
                       allow_methods=["GET", "POST"], allow_headers=["*"])

    @app.exception_handler(RequestValidationError)
    async def bad_request(_request: Request, exc: RequestValidationError):
        missing = any(item.get("loc", [None])[-1] == "image" for item in exc.errors())
        return error(422, "invalid_request", "Thiếu trường image" if missing else "Yêu cầu không hợp lệ")

    @app.get("/api/v1/health")
    def health():
        service = state["service"]
        if service is None:
            return JSONResponse({"status": "loading", "ready": False, "presets": {}}, status_code=503)
        readiness = service.ready_presets()
        ready = readiness[default_preset]
        body = {"status": "ok" if ready else "unavailable", "ready": ready, "default_preset": default_preset,
                "presets": readiness, "errors": service.errors, "runtime_profile": profile,
                "min_confidence": min_confidence}
        if "cpu_affinity" in state:
            body["cpu_affinity"] = state["cpu_affinity"]
        return JSONResponse(body, status_code=200 if ready else 503)

    @app.post("/api/v1/inspect")
    async def inspect(
        image: UploadFile = File(...), preset: str | None = Form(None),
        include_image: bool = Form(True),
        confidence: float | None = Form(None, ge=0, le=1),
    ):
        preset_name = preset or default_preset
        if preset_name not in presets:
            return error(422, "invalid_preset", f"Preset không hợp lệ: {preset_name}")
        selected_preset = presets[preset_name]
        if confidence is not None:
            if confidence < min_confidence:
                return error(422, "invalid_confidence", f"Minimum confidence for this detector is {min_confidence:g}")
            selected_preset = replace(selected_preset, min_confidence=confidence)
        service = state["service"]
        if service is None or not service.ready_presets()[preset_name]:
            return error(503, "model_not_ready", "Model chưa sẵn sàng")
        data = await image.read(limit + 1)
        if len(data) > limit:
            return error(413, "payload_too_large", f"Ảnh vượt giới hạn {limit // (1024 * 1024)} MB")
        try:
            inspect_image = partial(
                run_inspection, service, state["store"], data, selected_preset, geometry,
                include_image=include_image, inference=state.get("inference"),
            )
            if "processing" in state:
                return await asyncio.get_running_loop().run_in_executor(state["processing"], inspect_image)
            return await run_in_threadpool(inspect_image)
        except InputError as problem:
            return error(problem.status, problem.code, problem.message)

    @app.get("/api/v1/results/{request_id}/image")
    def result_image(request_id: str):
        entry = state["store"].get(request_id)
        if entry is None or entry["image"] is None:
            return error(404, "not_found", "Không tìm thấy kết quả")
        return Response(entry["image"], media_type=entry["image_type"])

    @app.get("/api/v1/results/{request_id}/crack-mask.png")
    def result_mask(request_id: str):
        entry = state["store"].get(request_id)
        if entry is None or entry["mask"] is None:
            return error(404, "not_found", "Không có mask cho kết quả này")
        return Response(entry["mask"], media_type="image/png")

    web_directory = config.get("web_directory")
    if web_directory is None:
        web_directory = Path(__file__).resolve().parents[2] / "web" / "uav"
    else:
        web_directory = Path(config.get("_base", Path.cwd())) / web_directory
    if web_directory.is_dir():
        app.mount("/uav", StaticFiles(directory=web_directory, html=True), name="uav")

    return app


def run_inspection(
    service, store: ResultStore, data: bytes, preset, geometry: InspectionGeometry = DEFAULT_GEOMETRY,
    *, include_image: bool = True, inference: ThreadPoolExecutor | None = None,
) -> dict:
    """Run models under the service lock and publish result images under one request ID."""
    started = time.perf_counter()
    rgb, kind = pipeline.decode_image(data)
    decoded = time.perf_counter()
    with service.lock:
        args = (rgb, preset, service.detector, service.segmenters[preset.segmenter], geometry)
        if inference is None:
            result = pipeline.inspect(*args)
        else:
            result = inference.submit(pipeline.inspect, *args).result()
    encode_start = time.perf_counter()
    image_bytes, image_type = pipeline.encode_image(rgb, kind) if include_image else (None, None)
    mask_bytes = None if result.crack_mask is None else pipeline.encode_mask(result.crack_mask)
    finished = time.perf_counter()

    request_id = uuid.uuid4().hex[:12]
    store.put(request_id, {"image": image_bytes, "image_type": image_type, "mask": mask_bytes})
    size = {"width": result.width, "height": result.height}
    timing = {"decode": (decoded - started) * 1000, **result.timing_ms,
              "encode": (finished - encode_start) * 1000, "total": (finished - started) * 1000}
    return {
        "request_id": request_id,
        "preset": preset.name,
        "image": {"url": f"/api/v1/results/{request_id}/image" if include_image else None, **size},
        "models": {"detector": service.detector_name, "detector_input_hw": list(preset.detector_hw),
                   "segmenter": service.segmenter_names[preset.segmenter], "roi_input_hw": [geometry.roi_size, geometry.roi_size]},
        "has_detections": bool(result.detections),
        "detections": result.detections,
        "crack_mask": None if mask_bytes is None else {"url": f"/api/v1/results/{request_id}/crack-mask.png", **size},
        "timing_ms": {key: round(value, 1) for key, value in timing.items()},
    }


# Lazily built so importing this module (tests) does not read config or load models.
def __getattr__(name):
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
