import io

import pytest
from conftest import scene
from fastapi.testclient import TestClient
from inspect_api import models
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
    assert body["source_image"] == {"width": 400, "height": 300}
    assert body["models"] == {"detector": "fake-det", "detector_input_hw": [960, 960],
                              "segmenter": "fake-seg", "roi_input_hw": [512, 512]}
    crack, spall = body["detections"]
    assert set(crack) == {"id", "class_id", "label", "confidence", "bbox_xyxy", "crop_xyxy", "mask_status"}
    assert crack["mask_status"] == "available" and spall["mask_status"] == "box_only"
    assert set(body["timing_ms"]) == {"decode", "resize", "detect", "segment_and_stitch", "encode", "total"}

    image = client.get(body["image"]["url"])
    mask = client.get(body["crack_mask"]["url"])
    assert image.headers["content-type"] == "image/jpeg" and mask.headers["content-type"] == "image/png"
    assert Image.open(io.BytesIO(image.content)).size == Image.open(io.BytesIO(mask.content)).size == (400, 300)


def test_fast_preset_with_empty_mask(client):
    body = post(client, jpeg(), preset="demo_960_fast").json()
    assert body["crack_mask"] is None and body["detections"][0]["mask_status"] == "empty"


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


def test_defect_review_and_assets_survive_restart(fake_service, monkeypatch, tmp_path):
    monkeypatch.setenv("SDD_REVIEW_DB", str(tmp_path / "reviews.sqlite3"))

    def load(_config):
        return fake_service

    with TestClient(create_app(CONFIG, load=load)) as client:
        result = post(client, jpeg()).json()
        crack, spalling = result["detections"]
        crack_path = f"/api/v1/defects/{crack['defect_id']}"
        original_bytes = client.get(result["image"]["url"]).content
        mask_bytes = client.get(result["crack_mask"]["url"]).content
        body = {"status": "confirmed", "note": "Crack confirmed after image review"}
        response = client.patch(crack_path, json=body)
        assert response.status_code == 200
        review = response.json()
        assert review["status"] == body["status"] and review["note"] == body["note"]
        assert review["reviewed_at"]
        assert client.patch(crack_path, json=body).json() == review

    with TestClient(create_app(CONFIG, load=load)) as client:
        first_page = client.get("/api/v1/defects?limit=1").json()
        assert [row["id"] for row in first_page["defects"]] == [spalling["defect_id"]]
        assert first_page["defects"][0]["status"] == "pending"
        second_page = client.get("/api/v1/defects", params={"before": first_page["next_cursor"]})
        assert second_page.json() == {"defects": [review], "next_cursor": None}
        assert client.get(crack_path).json() == review
        assert review["detection"]["bbox_xyxy"] == crack["bbox_xyxy"]
        assert review["detection"]["crop_xyxy"] == crack["crop_xyxy"]

        image = client.get(review["image"]["url"])
        mask = client.get(review["crack_mask"]["url"])
        assert image.status_code == 200 and image.content == original_bytes
        assert mask.status_code == 200 and mask.content == mask_bytes

        pending = client.patch(crack_path, json={"status": "pending"}).json()
        assert pending["reviewed_at"] is None and pending["note"] == body["note"]


def test_empty_inspections_and_malformed_reviews_do_not_create_defects(fake_service, tmp_path):
    fake_service.detector.boxes = fake_service.detector.classes = fake_service.detector.scores = ()
    config = CONFIG | {"review_db": tmp_path / "reviews.sqlite3"}
    with TestClient(create_app(config, load=lambda _cfg: fake_service)) as client:
        result = post(client, jpeg()).json()
        assert result["detections"] == []
        assert client.get(result["image"]["url"]).status_code == 200
        assert client.get("/api/v1/defects").json() == {"defects": [], "next_cursor": None}
        assert client.get("/api/v1/defects?before=0").status_code == 422

        defect = "/api/v1/defects/missing"
        assert client.get(defect).status_code == 404
        assert client.patch(defect, json={"status": "rejected"}).status_code == 404
        assert client.patch(defect, json={"status": "unknown"}).status_code == 422
        body = {"status": "pending", "note": "a" * 1001}
        assert client.patch(defect, json=body).status_code == 422
        malformed = client.patch(defect, content="{", headers={"Content-Type": "application/json"})
        assert malformed.status_code == 422


def test_only_enabled_presets_are_warmed(monkeypatch, tmp_path):
    detector_sizes = []
    monkeypatch.setattr(models, "YoloDetector", lambda *_: lambda _rgb, size: detector_sizes.append(size))
    monkeypatch.setattr(models, "YoloSegmenter", lambda *_: lambda _batch: None)
    config = {
        "_base": tmp_path,
        "enabled_presets": ["demo_960_quality"],
        "detector": {"weights": "detector.pt"},
        "segmenters": {"yolo": {"weights": "segmenter.pt"}, "cnn": {}},
    }
    service = models.load_service(config)
    assert detector_sizes == [(960, 960)] and service.errors == {}
    assert service.ready_presets() == {
        "demo_960_quality": True, "demo_960_fast": False, "demo_fhd_quality": False,
    }


@pytest.mark.parametrize("preset, divisor, tensor_hw", [
    ("demo_fhd_quality", 2, (1088, 1920)),
    ("demo_960_quality", 4, (960, 960)),
])
def test_large_upload_resizes_before_detect_and_stitches_on_visible_image(
    fake_service, client, preset, divisor, tensor_hw,
):
    upload = Image.new("RGB", (3840, 2160), "black")
    upload.paste("white", (520, 400, 640, 520))
    buffer = io.BytesIO()
    upload.save(buffer, "JPEG")

    box = [value // divisor for value in (500, 380, 660, 540)]
    fake_service.detector.boxes = (box,)
    fake_service.detector.classes = (0,)
    fake_service.detector.scores = (0.9,)

    response = post(client, buffer.getvalue(), preset=preset)
    assert response.status_code == 200
    body = response.json()
    width, height = 3840 // divisor, 2160 // divisor
    assert body["source_image"] == {"width": 3840, "height": 2160}
    assert fake_service.detector.calls == [((height, width, 3), tensor_hw)]
    assert body["image"] == {"url": f"/api/v1/results/{body['request_id']}/image",
                             "width": width, "height": height}
    crack, = body["detections"]
    assert crack["bbox_xyxy"] == box
    assert crack["crop_xyxy"] == [box[0] - 16, box[1] - 16, box[2] + 16, box[3] + 16]
    assert crack["mask_status"] == "available"

    image = Image.open(io.BytesIO(client.get(body["image"]["url"]).content))
    mask = Image.open(io.BytesIO(client.get(body["crack_mask"]["url"]).content))
    assert image.size == mask.size == (width, height)
    assert mask.getpixel((580 // divisor, 460 // divisor)) == 255
    assert mask.getpixel((0, 0)) == 0
