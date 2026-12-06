"""Serve the inspection API and UAV console with FastAPI.

POST /api/v1/inspect            multipart: image (JPEG/PNG), preset (optional)
GET  /api/v1/health             model readiness
GET  /api/v1/results/{id}/image            resized, EXIF-corrected image before detector padding
GET  /api/v1/results/{id}/crack-mask.png   8-bit mask, 0 background / 255 crack
GET  /api/v1/defects                       stored detections (paginated)
GET/PATCH /api/v1/defects/{id}             read a detection or save its review

Run:  uvicorn inspect_api.app:app --app-dir backend --host 0.0.0.0 --port 8000
Config path: env SDD_BACKEND_CONFIG (default backend/config.yaml).
"""
from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Callable, Literal

from fastapi import FastAPI, File, Form, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from . import pipeline
from .pipeline import DEFAULT_GEOMETRY, DEFAULT_PRESET, PRESETS, InputError, InspectionGeometry
from .reviews import MAX_CURSOR, ReviewStore

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"
LOGGER = logging.getLogger(__name__)


class ReviewUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["pending", "confirmed", "rejected"]
    note: Annotated[str, Field(max_length=1000)] | None = None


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
    results = ResultStore(int(config.get("results_kept", 32)))
    review_path = os.environ.get("SDD_REVIEW_DB", config.get("review_db"))
    reviews = ReviewStore(Path(config.get("_base", Path.cwd())) / review_path) if review_path else None
    state = {"service": None}

    @asynccontextmanager
    async def lifespan(_app):
        if reviews is not None:
            await run_in_threadpool(reviews.initialize)
        state["service"] = await run_in_threadpool(load, config)   # load once, reuse per request
        yield

    app = FastAPI(title="Structural defect inspection", version="1.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=config.get("cors_origins", ["*"]),
                       allow_methods=["GET", "POST", "PATCH"], allow_headers=["*"])

    @app.exception_handler(RequestValidationError)
    async def bad_request(_request: Request, exc: RequestValidationError):
        missing = any(item.get("loc", [None])[-1] == "image" for item in exc.errors())
        return error(422, "invalid_request", "Thiếu trường image" if missing else "Yêu cầu không hợp lệ")

    @app.exception_handler(sqlite3.Error)
    async def review_database_error(_request: Request, exc: sqlite3.Error):
        LOGGER.exception("Review database operation failed", exc_info=exc)
        return error(503, "review_database_unavailable", "Không thể truy cập cơ sở dữ liệu review")

    @app.get("/api/v1/health")
    def health():
        service = state["service"]
        if service is None:
            return JSONResponse({"status": "loading", "ready": False, "presets": {}}, status_code=503)
        presets = service.ready_presets()
        ready = presets.get(DEFAULT_PRESET, False)
        body = {"status": "ok" if ready else "unavailable", "ready": ready, "default_preset": DEFAULT_PRESET,
                "presets": presets, "errors": service.errors}
        return JSONResponse(body, status_code=200 if ready else 503)

    @app.post("/api/v1/inspect")
    async def inspect(image: UploadFile = File(...), preset: str | None = Form(None)):
        preset_name = preset or DEFAULT_PRESET
        if preset_name not in PRESETS:
            return error(422, "invalid_preset", f"Preset không hợp lệ: {preset_name}")
        service = state["service"]
        if service is None or not service.ready_presets()[preset_name]:
            return error(503, "model_not_ready", "Model chưa sẵn sàng")
        data = await image.read(limit + 1)
        if len(data) > limit:
            return error(413, "payload_too_large", f"Ảnh vượt giới hạn {limit // (1024 * 1024)} MB")
        try:
            return await run_in_threadpool(
                run_inspection, service, results, data, PRESETS[preset_name], geometry, reviews=reviews
            )
        except InputError as problem:
            return error(problem.status, problem.code, problem.message)

    @app.get("/api/v1/results/{request_id}/image")
    def result_image(request_id: str):
        entry = results.get(request_id)
        asset = (entry["image"], entry["image_type"]) if entry else None
        if asset is None and reviews is not None:
            asset = reviews.get_media(request_id)
        if asset is None:
            return error(404, "not_found", "Không tìm thấy kết quả")
        return Response(asset[0], media_type=asset[1])

    @app.get("/api/v1/results/{request_id}/crack-mask.png")
    def result_mask(request_id: str):
        entry = results.get(request_id)
        if entry is not None and entry["mask"] is not None:
            return Response(entry["mask"], media_type="image/png")
        asset = reviews.get_media(request_id, mask=True) if entry is None and reviews else None
        if asset is not None:
            return Response(asset[0], media_type=asset[1])
        return error(404, "not_found", "Không có mask cho kết quả này")

    if reviews is not None:
        @app.get("/api/v1/defects")
        def list_defects(
            limit: Annotated[int, Query(ge=1, le=100)] = 50,
            before: Annotated[int | None, Query(gt=0, le=MAX_CURSOR)] = None,
        ):
            return reviews.list_defects(limit, before)

        @app.get("/api/v1/defects/{defect_id}")
        def get_defect(defect_id: str):
            record = reviews.get_defect(defect_id)
            if record is None:
                return error(404, "not_found", "Không tìm thấy defect")
            return record

        @app.patch("/api/v1/defects/{defect_id}")
        def update_defect(defect_id: str, review: ReviewUpdate):
            record = reviews.update_review(defect_id, review.status, review.note)
            if record is None:
                return error(404, "not_found", "Không tìm thấy defect")
            return record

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
    *, reviews: ReviewStore | None = None,
) -> dict:
    """Run models under the service lock and publish result images under one request ID."""
    started = time.perf_counter()
    rgb, kind = pipeline.decode_image(data)
    decoded = time.perf_counter()
    source_height, source_width = rgb.shape[:2]
    rgb = pipeline.resize_for_preset(rgb, preset)
    resized = time.perf_counter()
    with service.lock:
        result = pipeline.inspect(
            rgb, preset, service.detector, service.segmenters[preset.segmenter], geometry
        )
    encode_start = time.perf_counter()
    image_bytes, image_type = pipeline.encode_image(rgb, kind)
    mask_bytes = None if result.crack_mask is None else pipeline.encode_mask(result.crack_mask)
    finished = time.perf_counter()

    request_id = uuid.uuid4().hex[:12]
    assets = {"image": image_bytes, "image_type": image_type, "mask": mask_bytes}
    size = {"width": result.width, "height": result.height}
    timing = {"decode": (decoded - started) * 1000, "resize": (resized - decoded) * 1000,
              **result.timing_ms,
              "encode": (finished - encode_start) * 1000, "total": (finished - started) * 1000}
    response = {
        "request_id": request_id,
        "preset": preset.name,
        "image": {"url": f"/api/v1/results/{request_id}/image", **size},
        "source_image": {"width": source_width, "height": source_height},
        "models": {"detector": service.detector_name, "detector_input_hw": list(preset.detector_hw),
                   "segmenter": service.segmenter_names[preset.segmenter], "roi_input_hw": [geometry.roi_size, geometry.roi_size]},
        "has_detections": bool(result.detections),
        "detections": result.detections,
        "crack_mask": None if mask_bytes is None else {"url": f"/api/v1/results/{request_id}/crack-mask.png", **size},
        "timing_ms": {key: round(value, 1) for key, value in timing.items()},
    }
    if reviews is not None and result.detections:
        defect_ids = reviews.save(response, assets)
        response["detections"] = [
            {**detection, "defect_id": defect_id}
            for detection, defect_id in zip(result.detections, defect_ids, strict=True)
        ]
    else:
        store.put(request_id, assets)
    return response


# Lazily built so importing this module (tests) does not read config or load models.
def __getattr__(name):
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
