"""Exercise the Pi profile's HTTP path, model tensors and Linux affinity."""

import os
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from inspect_api import onnx_cpu, pipeline
from inspect_api.app import create_app
from test_api import jpeg, post


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="Linux affinity is required")
def test_pi_profile_pins_model_forwards_and_processing(monkeypatch, tmp_path):
    cores = sorted(os.sched_getaffinity(0))[:4]
    if len(cores) < 4:
        pytest.skip("four available cores are required")
    detector, cnn, *processing = cores
    (tmp_path / "resolved.yaml").write_text("data: {mean: [0, 0, 0], std: [1, 1, 1]}")
    forwards = {"detector": [], "cnn": []}

    class Session:
        def __init__(self, path):
            self.name = path.stem
            assert os.sched_getaffinity(0) == {detector if self.name == "detector" else cnn}

        def get_inputs(self):
            shape = [1, 3, 544, 960] if self.name == "detector" else ["batch", 3, 64, 64]
            return [SimpleNamespace(shape=shape, type="tensor(float)", name="image")]

        def get_outputs(self):
            return ["output"]

        def run(self, _, inputs):
            forwards[self.name].append(os.sched_getaffinity(0))
            if self.name == "detector":
                assert inputs["image"].shape == (1, 3, 544, 960)
                return [np.array([480, 272, 150, 150, .9, .1, .1], dtype=np.float32).reshape(1, 7, 1)]
            assert inputs["image"].shape == (1, 3, 64, 64)
            return [np.full((1, 1, 64, 64), 4, dtype=np.float32)]

    letterbox, encode = pipeline.letterbox, pipeline.encode_mask

    def crop(*args):
        assert os.sched_getaffinity(0) == set(processing)
        return letterbox(*args)

    def encode_mask(*args):
        assert os.sched_getaffinity(0) == set(processing)
        return encode(*args)

    monkeypatch.setattr(onnx_cpu, "_open_session", Session)
    monkeypatch.setattr(pipeline, "letterbox", crop)
    monkeypatch.setattr(pipeline, "encode_mask", encode_mask)
    config = {
        "_base": tmp_path, "device": "cpu", "default_preset": "demo_960_fast",
        "cpu_affinity": {"detector": detector, "cnn": cnn, "processing": processing},
        "detector": {"weights": "detector.onnx", "input_hw": [544, 960]},
        "segmenters": {"cnn": {"weights": "cnn.onnx", "resolved": "resolved.yaml"}},
        "roi": {"size": 64, "batch": 1},
    }
    before = os.sched_getaffinity(0)
    with TestClient(create_app(config)) as client:
        health = client.get("/api/v1/health")
        assert health.status_code == 200
        assert health.json()["cpu_affinity"] == {"detector": [detector], "cnn": [cnn], "processing": processing}
        result = post(client, jpeg())
        assert result.status_code == 200
        assert result.json()["preset"] == "demo_960_fast"
        assert result.json()["models"]["detector_input_hw"] == [544, 960]
        assert client.get(result.json()["crack_mask"]["url"]).status_code == 200

    assert os.sched_getaffinity(0) == before
    assert forwards == {"detector": [{detector}, {detector}], "cnn": [{cnn}, {cnn}]}
