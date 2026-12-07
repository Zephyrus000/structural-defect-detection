import io
import threading

import pytest
from conftest import scene
from fastapi.testclient import TestClient
from inspect_api.app import create_app
from inspect_api.models import Service
from PIL import Image

CONFIG = {"max_upload_mb": 0.5, "results_kept": 2, "cors_origins": ["*"]}


def jpeg(rgb=None):
    buffer = io.BytesIO()
    Image.fromarray(scene() if rgb is None else rgb).save(buffer, "JPEG", quality=95)
    return buffer.getvalue()


@pytest.fixture
def client(fake_service):
    with TestClient(create_app(dict(CONFIG), load=lambda _cfg: fake_service)) as test_client:
        yield test_client


def post(client, data, **form):
    return client.post("/api/v1/inspect", files={"image": ("a.jpg", data, "image/jpeg")}, data=form)


def test_health_ready(client):
    body = client.get("/api/v1/health").json()
    assert body["ready"] and body["presets"] == {"demo_960_quality": True, "demo_960_fast": True,
                                                 "demo_fhd_quality": True}


def test_confidence_filters_before_segmentation(client):
    body = post(client, jpeg(), confidence="0.85").json()
    assert [item["label"] for item in body["detections"]] == ["crack"]
    assert body["crack_mask"] is not None
    body = post(client, jpeg(), confidence="0.90").json()
    assert body["detections"] == [] and body["crack_mask"] is None
    assert post(client, jpeg(), confidence="0.10").status_code == 422
    assert post(client, jpeg(), confidence="1.01").status_code == 422


def test_runtime_profile_in_health(fake_service, monkeypatch):
    monkeypatch.setenv("SDD_RUNTIME_PROFILE", "pi5")
    config = {**CONFIG, "device": "cpu", "detector": {"options": {"conf": 0.4}}}
    with TestClient(create_app(config, load=lambda _cfg: fake_service)) as client:
        health = client.get("/api/v1/health").json()
        assert health["runtime_profile"] == "pi5"
        assert health["min_confidence"] == 0.4


def test_serves_uav_photo_inspection(client):
    page = client.get("/uav/", follow_redirects=False)
    assert page.status_code == 200
    assert 'id="inspect-form"' in page.text
    assert client.get("/uav/photo-inspection.js").status_code == 200


def test_inspect_contract_and_result_urls(client):
    response = post(client, jpeg())
    assert response.status_code == 200
    body = response.json()
    assert body["preset"] == "demo_960_quality" and body["has_detections"]
    assert body["image"]["width"] == 400 and body["image"]["height"] == 300
    assert body["models"] == {"detector": "fake-det", "detector_input_hw": [960, 960],
                              "segmenter": "fake-seg", "roi_input_hw": [512, 512]}
    crack, spall = body["detections"]
    assert set(crack) == {"id", "class_id", "label", "confidence", "bbox_xyxy", "crop_xyxy", "mask_status"}
    assert crack["mask_status"] == "available" and spall["mask_status"] == "box_only"
    assert set(body["timing_ms"]) == {"decode", "detect", "segment_and_stitch", "encode", "total"}

    image = client.get(body["image"]["url"])
    mask = client.get(body["crack_mask"]["url"])
    assert image.headers["content-type"] == "image/jpeg" and mask.headers["content-type"] == "image/png"
    assert Image.open(io.BytesIO(image.content)).size == Image.open(io.BytesIO(mask.content)).size == (400, 300)


def test_fast_preset_with_empty_mask(client):
    body = post(client, jpeg(), preset="demo_960_fast").json()
    assert body["crack_mask"] is None and body["detections"][0]["mask_status"] == "empty"


def test_client_owned_frame_keeps_geometry_and_mask_without_an_image_asset(client):
    response = post(client, jpeg(), include_image="false")
    assert response.status_code == 200
    body = response.json()
    assert body["image"] == {"width": 400, "height": 300, "url": None}
    assert body["detections"][0]["mask_status"] == "available"
    mask = client.get(body["crack_mask"]["url"])
    assert mask.status_code == 200
    assert Image.open(io.BytesIO(mask.content)).size == (400, 300)
    assert client.get(f"/api/v1/results/{body['request_id']}/image").status_code == 404


def test_inference_reuses_the_worker_that_loaded_models(fake_service):
    worker_ids = []
    detector = fake_service.detector

    def load(_config):
        worker_ids.append(threading.get_ident())
        return fake_service

    def detect(image, size):
        worker_ids.append(threading.get_ident())
        return detector(image, size)

    fake_service.detector = detect
    with TestClient(create_app(CONFIG, load=load)) as client:
        assert post(client, jpeg()).status_code == 200

    assert len(worker_ids) == 2 and worker_ids[0] == worker_ids[1]


def test_configured_roi_geometry_reaches_the_segmenter(fake_service):
    fake_service.detector.classes = (0, 0)
    segmenter = fake_service.segmenters["yolo"]
    shapes = []

    def segment(batch):
        shapes.append(batch.shape)
        return segmenter(batch)

    fake_service.segmenters["yolo"] = segment
    config = CONFIG | {"roi": {"size": 128, "batch": 1, "margin": 0, "minimum_margin": 4}}
    with TestClient(create_app(config, load=lambda _cfg: fake_service)) as client:
        response = post(client, jpeg())

    assert response.status_code == 200
    result = response.json()
    assert result["models"]["roi_input_hw"] == [128, 128]
    assert result["detections"][0]["crop_xyxy"] == [96, 76, 224, 204]
    assert shapes == [(1, 128, 128, 3), (1, 128, 128, 3)]


def test_no_detections_is_200(fake_service, client):
    fake_service.detector.boxes, fake_service.detector.classes, fake_service.detector.scores = (), (), ()
    body = post(client, jpeg()).json()
    assert body["has_detections"] is False and body["detections"] == [] and body["crack_mask"] is None


@pytest.mark.parametrize("data,form,status,code", [
    (b"GIF89a.....", {}, 415, "unsupported_media_type"),
    (b"\xff\xd8\xff\xe0 broken", {}, 422, "invalid_image"),
    (None, {"preset": "nope"}, 422, "invalid_preset"),
    (b"\xff\xd8\xff" + b"0" * 600_000, {}, 413, "payload_too_large"),
], ids=["unsupported-type", "invalid-image", "invalid-preset", "upload-too-large"])
def test_errors_use_contract_format(client, data, form, status, code):
    response = post(client, jpeg() if data is None else data, **form)
    assert response.status_code == status and response.json()["error"]["code"] == code
    assert response.json()["error"]["message"]


def test_missing_image_field(client):
    response = client.post("/api/v1/inspect", data={"preset": "demo_960_quality"})
    assert response.status_code == 422 and response.json()["error"]["code"] == "invalid_request"


def test_model_not_ready_is_503():
    broken = Service("det", None, {}, {}, {"detector": "FileNotFoundError: best.pt"})
    with TestClient(create_app(dict(CONFIG), load=lambda _cfg: broken)) as test_client:
        assert test_client.get("/api/v1/health").status_code == 503
        response = post(test_client, jpeg())
        assert response.status_code == 503 and response.json()["error"]["code"] == "model_not_ready"


def test_old_results_are_evicted(client):
    first = post(client, jpeg()).json()
    post(client, jpeg()), post(client, jpeg())       # results_kept = 2
    response = client.get(first["image"]["url"])
    assert response.status_code == 404 and response.json()["error"]["code"] == "not_found"
