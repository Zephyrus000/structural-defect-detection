"""Reconcile two baseline runs and audit the YOLO attribution path on real cases."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from explain_cubit_detections import (
    CLASSES,
    clip_boxes,
    detect,
    grad_cam,
    image_tensor,
    load_frame,
    sha256,
    summary,
    verify_predictor,
)
from ultralytics import YOLO
from ultralytics.utils.ops import xywh2xyxy


def load_run(path, device):
    run = json.loads(path.read_text(encoding="utf-8"))
    weights = Path(run["checkpoint"])
    if sha256(weights) != run["checkpoint_sha256"]:
        raise ValueError("checkpoint fingerprint differs from baseline")
    split = Path(run["split_list"])
    if sha256(split) != run["split_list_sha256"]:
        raise ValueError("test split fingerprint differs from baseline")
    if torch.device(device).type == "cuda":
        torch.backends.cudnn.conv.fp32_precision = "ieee"
    else:
        torch.set_num_threads(4)
    cv2.setNumThreads(1)
    model = YOLO(str(weights)).model.float().eval()
    model.fuse(verbose=False).to(device).requires_grad_(False)
    return run, model


def audit(model, run, device):
    args = SimpleNamespace(imgsz=run["settings"]["imgsz"], device=device)
    official = YOLO(run["checkpoint"])
    rows = run["cases"]
    unique = {(row["class"], row["outcome"], row["feature_stride"]) for row in rows}
    probes = [next(row for row in rows if (row["class"], row["outcome"], row["feature_stride"])
                   == key) for key in sorted(unique)]
    pairs = [(a, b) for i, a in enumerate(rows) for b in rows[i+1:]
             if a["image"] == b["image"] and a["class"] == b["class"]
             and a["anchor"] != b["anchor"]]
    if not pairs:
        raise ValueError("need two same-image targets for isolation verification")
    first, second = pairs[0]
    checks = []
    for row in probes + [first, second, first]:
        frame = load_frame(Path(run["dataset"]) / "images/test" / row["image"], args.imgsz)
        assert sha256(frame.path) == row["image_sha256"]
        assert sha256(frame.label_path) == row["annotation_sha256"]
        inp = image_tensor([frame.image], device).requires_grad_()
        decoded, raw = model(inp)
        boxes, anchors = detect(decoded)[0]
        verify_predictor(frame, boxes, official, args)
        anchor = row["anchor"]
        cls = next(index for index, name in CLASSES.items() if name == row["class"])
        indices = np.flatnonzero(anchors == anchor)
        assert len(indices) == 1 and boxes[indices[0], 5] == cls
        logit = raw["scores"][0, cls, anchor]
        torch.testing.assert_close(logit.sigmoid(), decoded[0, cls + 4, anchor])
        torch.testing.assert_close(logit.sigmoid(), decoded[0, 4:, anchor].max())
        raw_box = xywh2xyxy(decoded[0, :4, anchor].detach()[None]).cpu().numpy()
        np.testing.assert_allclose(raw_box[0], boxes[indices[0], :4], atol=1e-4)
        clip_boxes(raw_box, frame.content)
        np.testing.assert_allclose(raw_box[0], row["box_xyxy"], atol=0.15, rtol=0)
        features = raw["feats"]
        counts = [int(f.shape[-1] * f.shape[-2]) for f in features]
        level = int(np.searchsorted(np.cumsum(counts), anchor, side="right"))
        gradients = torch.autograd.grad(logit, features, allow_unused=True, retain_graph=True)
        whole = gradients[level]
        assert whole is not None and whole.abs().max() > 0 and torch.isfinite(whole).all()
        assert all(feature.grad is None for feature in model.parameters())
        independent = (whole.mean((2, 3), keepdim=True) * features[level]).sum(1)[0]
        independent = cv2.resize(independent.clamp_min(0).detach().cpu().numpy(),
                                 (args.imgsz, args.imgsz), interpolation=cv2.INTER_LINEAR)
        cam, stride = grad_cam(logit, features, anchor, args.imgsz)
        np.testing.assert_allclose(cam, independent, rtol=1e-6, atol=1e-9)
        assert stride == row["feature_stride"]
        left, top, right, bottom = frame.content
        h, w = frame.original_shape
        assert (right-left, bottom-top) == (
            round(w * args.imgsz/max(h, w)), round(h * args.imgsz/max(h, w)),
        )
        if row["status"] == "measured":
            p = row["target"]["patch_xyxy"]
            x, y, x2, y2 = p
            assert left <= x < x2 <= right and top <= y < y2 <= bottom
            area = x2 - x
            summed = cv2.boxFilter(cam[top:bottom, left:right], cv2.CV_64F, (area, area),
                                   normalize=False, anchor=(0, 0))
            summed = summed[:bottom-top-area+1, :right-left-area+1]
            np.testing.assert_allclose(cam[y:y2, x:x2].sum(dtype=np.float64), summed.max(),
                                       atol=5e-6, rtol=1e-3)
        checks.append({
            "image": row["image"], "anchor": anchor, "class": row["class"], "stride": stride,
            "grid_shape": list(features[level].shape[-2:]),
            "nonzero_gradient_strides": [args.imgsz // f.shape[-1] for f, g in zip(features, gradients)
                                          if g is not None and g.abs().max() > 0],
            "map_sha256": hashlib.sha256(cam.tobytes()).hexdigest(),
        })
    assert checks[-3]["map_sha256"] == checks[-1]["map_sha256"]
    assert checks[-2]["map_sha256"] != checks[-1]["map_sha256"]
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("reproduction", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    original, model = load_run(args.original, args.device)
    reproduction = json.loads(args.reproduction.read_text(encoding="utf-8"))
    for field in ("cases", "survey", "summary", "checkpoint_sha256", "split_list_sha256"):
        assert original[field] == reproduction[field], f"baseline replay mismatch in {field}"
    rows = original["cases"]
    excluded = [row for row in rows if row["status"] != "measured"]
    assert original["summary"] == summary(rows, original["settings"]["seed"])
    assert sum(s["measured"] for s in original["summary"]) == len(rows) - len(excluded)
    result = {
        "reproduction": "exact equality of cases, perturbations, survey and bootstrap summaries",
        "sampled": len(rows), "positive_cam": len(rows)-len(excluded),
        "unavailable": excluded, "target_and_alignment_checks": audit(model, original, args.device),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(rows)} cases, {len(excluded)} zero CAMs, "
          f"{len(result['target_and_alignment_checks'])} real-checkpoint probes")


if __name__ == "__main__":
    main()
