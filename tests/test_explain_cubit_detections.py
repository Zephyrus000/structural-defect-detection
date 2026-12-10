import numpy as np

from scripts.explain_cubit_detections import match_predictions, occlusion_patches


def test_matching_prioritizes_confidence_and_requires_same_class():
    labels = np.array([[0, 0, 10, 10, 0], [20, 20, 30, 30, 1]])
    detections = np.array([
        [0, 0, 10, 10, 0.8, 0],
        [0, 0, 10, 10, 0.9, 0],
        [20, 20, 30, 30, 0.7, 2],
    ])

    np.testing.assert_array_equal(match_predictions(detections, labels), [-1, 0, -1])


def test_occlusion_uses_hottest_valid_patch_and_equal_area_controls():
    cam = np.zeros((80, 100), dtype=np.float32)
    cam[:10] = 99  # Letterbox padding must not influence patch selection.
    cam[30:40, 40:50] = 1
    target, controls = occlusion_patches(cam, (0, 10, 100, 70), 10, 4, np.random.default_rng(42))

    assert target == (40, 30, 50, 40)
    assert len(set(controls)) == 4
    for x1, y1, x2, y2 in controls:
        assert 0 <= x1 < x2 <= 100 and 10 <= y1 < y2 <= 70
        assert (x2 - x1, y2 - y1) == (10, 10)
        assert x2 <= 40 or x1 >= 50 or y2 <= 30 or y1 >= 40
