"""Unit tests for the Task 3 MLOps preprocessing, evaluation, and monitoring scripts."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_compute_sample_stats_and_data_quality(tmp_path: Path) -> None:
    preproc = _load_module("preprocess_new_data", "scripts/mlops/preprocess_new_data.py")
    monitor = _load_module("monitor", "scripts/mlops/monitor.py")

    img = np.full((32, 32, 3), 120, dtype=np.uint8)
    img[10:20, 10:20] = 200
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[12:18, 12:18] = 255

    Image.fromarray(img).save(tmp_path / "sample.png")
    Image.fromarray(mask).save(tmp_path / "sample-mask.png")
    (tmp_path / "manifest.csv").write_text(
        "sample_id,split,image,mask\ntrain/1,train,sample.png,sample-mask.png\n",
        encoding="utf-8",
    )

    stats = preproc.compute_sample_stats(
        tmp_path,
        {"sample_id": "train/1", "split": "train", "image": "sample.png", "mask": "sample-mask.png"},
    )
    assert stats["width"] == 32 and stats["height"] == 32
    assert 0.0 < stats["crack_pixel_ratio"] < 0.2
    assert stats["blur_laplacian"] > 0.0

    dq = monitor.check_data_quality(tmp_path)
    assert dq["status"] == "PASS"
    assert dq["checked_samples"] == 1
    assert dq["issues"] == []


def test_detect_data_drift_flags_large_shift() -> None:
    monitor = _load_module("monitor", "scripts/mlops/monitor.py")
    ref = [
        {"brightness_mean": 0.50, "contrast_std": 0.12, "blur_laplacian": 0.02, "crack_pixel_ratio": 0.02},
        {"brightness_mean": 0.52, "contrast_std": 0.13, "blur_laplacian": 0.021, "crack_pixel_ratio": 0.022},
    ]
    shifted = [
        {"brightness_mean": 0.15, "contrast_std": 0.12, "blur_laplacian": 0.02, "crack_pixel_ratio": 0.02},
        {"brightness_mean": 0.18, "contrast_std": 0.13, "blur_laplacian": 0.021, "crack_pixel_ratio": 0.022},
    ]
    thresholds = {
        "brightness_shift_threshold": 0.25,
        "contrast_shift_threshold": 0.30,
        "blur_shift_threshold": 0.35,
        "crack_ratio_shift_threshold": 0.50,
        "ks_pvalue_threshold": 0.05,
    }
    res = monitor.detect_data_drift(ref, shifted, thresholds)
    assert res["drift_detected"] is True
    assert res["features"]["brightness_mean"]["drift_detected"] is True
    assert res["features"]["contrast_std"]["drift_detected"] is False
