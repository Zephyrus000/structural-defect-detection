import io

import numpy as np
import pytest
from conftest import SPALL_BOX as SPALL
from conftest import BrightSegmenter, EmptySegmenter, FakeDetector, scene
from inspect_api import pipeline
from inspect_api.pipeline import PRESETS, InputError
from PIL import Image


def test_crop_padding_uses_floor_ceil_min16_and_clips():
    assert pipeline.crop_bounds((100.5, 80.5, 220.2, 200.2), 400, 300) == (82, 62, 239, 219)  # 15% of ~120
    assert pipeline.crop_bounds((10.0, 10.0, 30.0, 30.0), 400, 300) == (0, 0, 46, 46)        # min 16, clipped
    assert pipeline.crop_bounds((390.0, 290.0, 399.0, 299.0), 400, 300) == (374, 274, 400, 300)


def test_letterbox_and_restore_round_trip():
    crop = np.zeros((50, 100, 3), np.uint8)
    crop[20:30, 40:60] = 255
    canvas, box = pipeline.letterbox(crop)
    assert canvas.shape == (512, 512, 3)
    assert (box.resized_width, box.resized_height, box.pad_left, box.pad_top) == (512, 256, 0, 128)
    assert (canvas[:128] == 114).all() and (canvas[384:] == 114).all()
    back = pipeline.restore(canvas.mean(-1) / 255.0, box, 100, 50) >= 0.5
    assert back.shape == (50, 100) and back[22:28, 42:58].all() and not back[:15].any()


def test_letterbox_upscales_tiny_crop_to_at_least_one_pixel():
    canvas, box = pipeline.letterbox(np.zeros((1, 300, 3), np.uint8))
    assert box.resized_height >= 1 and box.resized_width == 512 and canvas.shape == (512, 512, 3)


def test_clean_boxes_clips_and_drops_degenerate():
    boxes = pipeline.clean_boxes([[-10, -5, 50, 60], [10, 10, 10, 40], [390, 280, 450, 400]],
                                 [0.9, 0.8, 1.2], [0, 1, 2], 400, 300)
    assert [b["bbox_xyxy"] for b in boxes] == [[0.0, 0.0, 50.0, 60.0], [390.0, 280.0, 400.0, 300.0]]
    assert [b["label"] for b in boxes] == ["crack", "moisture"] and boxes[1]["confidence"] == 1.0


def test_inspect_masks_crack_inside_box_and_keeps_box_only_classes():
    rgb, detector = scene(), FakeDetector()
    result = pipeline.inspect(rgb, PRESETS["demo_fhd_quality"], detector, BrightSegmenter())
    assert detector.calls == [((300, 400, 3), (1088, 1920))]
    crack, spall = result.detections
    assert crack["id"] == "d0" and crack["mask_status"] == "available" and crack["crop_xyxy"] == [82, 62, 238, 218]
    assert spall == {"id": "d1", "class_id": 1, "label": "spalling", "confidence": 0.74,
                     "bbox_xyxy": list(SPALL), "crop_xyxy": None, "mask_status": "box_only"}
    mask = result.crack_mask
    assert mask.shape == (300, 400)
    assert mask[150, 170] and mask[100, 120]          # on the drawn line
    assert not mask[100, 200] and not mask[:, 260:].any()


def test_inspect_empty_segmentation_gives_null_mask():
    result = pipeline.inspect(scene(), PRESETS["demo_960_fast"], FakeDetector(), EmptySegmenter())
    assert result.crack_mask is None and result.detections[0]["mask_status"] == "empty"


def test_inspect_without_crack_skips_segmenter():
    segmenter = BrightSegmenter()
    result = pipeline.inspect(scene(), PRESETS["demo_960_quality"], FakeDetector((SPALL,), (1,), (0.5,)), segmenter)
    assert segmenter.batches == [] and result.crack_mask is None
    assert result.detections[0]["mask_status"] == "box_only"


def test_inspect_batches_at_most_eight_rois_in_order():
    boxes = [(10.0 + 30 * i, 10.0, 30.0 + 30 * i, 30.0) for i in range(11)]
    segmenter = BrightSegmenter()
    result = pipeline.inspect(scene(), PRESETS["demo_960_quality"], FakeDetector(boxes, [0] * 11, [0.5] * 11), segmenter)
    assert segmenter.batches == [8, 3]
    assert [d["id"] for d in result.detections] == [f"d{i}" for i in range(11)]


def _encode(image, fmt, **kw):
    buffer = io.BytesIO()
    image.save(buffer, fmt, **kw)
    return buffer.getvalue()


def test_decode_applies_exif_orientation():
    image = Image.new("RGB", (40, 20), (200, 10, 10))
    exif = Image.Exif()
    exif[0x0112] = 6     # rotate 90 CW on display
    rgb, kind = pipeline.decode_image(_encode(image, "JPEG", exif=exif.tobytes()))
    assert kind == "JPEG" and rgb.shape == (40, 20, 3)


@pytest.mark.parametrize("data,status,code", [
    (b"GIF89a....", 415, "unsupported_media_type"),
    (b"\xff\xd8\xff\xe0 truncated", 422, "invalid_image"),
])
def test_decode_errors(data, status, code):
    with pytest.raises(InputError) as caught:
        pipeline.decode_image(data)
    assert (caught.value.status, caught.value.code) == (status, code)


def test_mask_png_is_8bit_0_255():
    png = pipeline.encode_mask(np.array([[True, False]]))
    values = np.asarray(Image.open(io.BytesIO(png)))
    assert Image.open(io.BytesIO(png)).mode == "L" and values.tolist() == [[255, 0]]
