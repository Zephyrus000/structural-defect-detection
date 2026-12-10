"""Freeze a second CUBIT-Det test cohort on image IDs absent from the first cohort."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from audit_cubit_xai import load_run
from explain_cubit_detections import CLASSES, image_tensor, load_frame, sha256, survey


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--per-stratum", type=int, default=12)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    baseline, model = load_run(args.baseline, args.device)
    used = {case["image"] for case in baseline["cases"]}
    paths = sorted((Path(baseline["dataset"]) / "images/test").glob("*.jpg"))
    official = set(Path(baseline["split_list"]).read_text().split())
    if {path.stem for path in paths} != official:
        parser.error("prepared images do not match the frozen test split")
    paths = [path for path in paths if path.name not in used]
    np.random.default_rng(args.seed).shuffle(paths)
    settings = SimpleNamespace(imgsz=baseline["settings"]["imgsz"], workers=4, batch=8,
                               device=args.device, per_stratum=args.per_stratum)
    selected, counts = survey(model, paths, settings)
    rows = []
    with torch.no_grad():
        for key in sorted(selected):
            for case in selected[key]:
                frame = load_frame(case.path, settings.imgsz)
                predictions, _ = model(image_tensor([frame.image], args.device))
                scores = predictions[0, 4:, case.anchor].cpu().tolist()
                rows.append({
                    "image": case.path.name, "image_sha256": sha256(frame.path),
                    "annotation_sha256": sha256(frame.label_path), "content_xyxy": frame.content,
                    "original_shape_hw": frame.original_shape, "class": key[0], "outcome": key[1],
                    "anchor": case.anchor, "feature_stride": (
                        8 if case.anchor < (settings.imgsz // 8) ** 2
                        else 16 if case.anchor < (settings.imgsz // 8) ** 2 + (settings.imgsz // 16) ** 2
                        else 32
                    ),
                    "box_xyxy": case.prediction[:4].tolist(),
                    "annotation_xyxy": None if case.annotation is None else case.annotation[:4].tolist(),
                    "original_scores": dict(zip(CLASSES.values(), scores, strict=True)),
                })
    assert not used & {row["image"] for row in rows}
    data = {key: baseline[key] for key in (
        "checkpoint", "checkpoint_sha256", "dataset", "split_list", "split_list_sha256", "settings"
    )}
    data |= {"cases": rows, "survey": counts, "images_scanned": len(paths), "selection_seed": args.seed,
             "excluded_first_cohort_images": len(used), "first_cohort_sha256": sha256(args.baseline)}
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
    print(f"Froze {len(rows)} detections from {len(paths)} disjoint test images")


if __name__ == "__main__":
    main()
