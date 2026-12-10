import numpy as np
import torch

from scripts.cubit_xai_methods import attribution, cluster_stats, patch_choices


def test_grad_cam_averages_gradients_and_hirescam_keeps_spatial_weights():
    activation = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])
    gradient = torch.tensor([[[[0.0, 0.0], [0.0, 4.0]]]])
    maps = attribution(activation, gradient, sigma=0)
    np.testing.assert_array_equal(maps["gradcam"], [[1, 2], [3, 4]])
    np.testing.assert_array_equal(maps["hirescam"], [[0, 0], [0, 16]])
    np.testing.assert_array_equal(maps["odam"], maps["hirescam"])


def test_patch_roles_have_equal_area_and_respect_padding_and_box_constraints():
    cam = np.zeros((140, 140), np.float32)
    cam[0:10] = 100
    cam[58:70, 59:71] = 1
    result = dict(patch_choices(cam, (10, 10, 130, 130), (30, 30, 100, 100), 12,
                                np.random.default_rng(42)))
    assert result["high"] == (59, 58, 71, 70)
    lx, ly, lr, lb = result["low"]
    assert 30 <= lx < lr <= 100 and 30 <= ly < lb <= 100
    bx, by, br, bb = result["background"]
    assert br <= 30 or bb <= 30 or bx >= 100 or by >= 100
    for x, y, r, b in result.values():
        assert 10 <= x < r <= 130 and 10 <= y < b <= 130
        assert r - x == b - y == 12


def test_bootstrap_treats_detections_as_paired_and_resamples_images():
    stats = cluster_stats([("a", 1.0), ("a", 3.0), ("b", 9.0)], seed=2)
    assert stats["n"] == 3 and stats["n_images"] == 2
    assert stats["mean"] == 13 / 3
    assert stats["ci95"] == [2.0, 9.0]
