"""Run box-specific Grad-CAM and paired occlusion on the CUBIT-Det test split."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import batched
from pathlib import Path

import cv2
import numpy as np
import torch
import ultralytics
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import scale_boxes

CLASSES = {0: "crack", 1: "spalling", 2: "moisture"}
PREDICT = dict(
    conf=0.25, iou=0.70, max_det=300, rect=False, quantize=32, channels_last=False, verbose=False
)
MATCH_IOU = 0.50
BLUR_SIGMA = 16


@dataclass
class Frame:
    path: Path
    label_path: Path
    image: np.ndarray
    content: tuple[int, int, int, int]
    original_shape: tuple[int, int]
    labels: np.ndarray


@dataclass
class Case:
    path: Path
    prediction: np.ndarray
    anchor: int
    annotation: np.ndarray | None

    @property
    def class_id(self):
        return int(self.prediction[5])

    @property
    def group(self):
        return CLASSES[self.class_id], "TP" if self.annotation is not None else "FP"


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def box_iou(box, candidates):
    intersections = (
        np.minimum(box[2:4], candidates[:, 2:4]) - np.maximum(box[:2], candidates[:, :2])
    ).clip(min=0).prod(axis=1)
    area = (box[2:4] - box[:2]).prod()
    candidate_areas = (candidates[:, 2:4] - candidates[:, :2]).prod(axis=1)
    union = area + candidate_areas - intersections
    return np.divide(intersections, union, out=np.zeros_like(union, dtype=float), where=union > 0)


def match_predictions(detections, labels):
    """Match at most one same-class prediction per label, highest confidence first."""
    matches = np.full(len(detections), -1, dtype=int)
    available = np.ones(len(labels), dtype=bool)
    for index in np.argsort(-detections[:, 4], kind="stable"):
        prediction = detections[index]
        eligible = np.flatnonzero(available & (labels[:, 4] == prediction[5]))
        if eligible.size:
            overlap = box_iou(prediction[:4], labels[eligible, :4])
            best = overlap.argmax()
            if overlap[best] >= MATCH_IOU:
                matches[index] = eligible[best]
                available[matches[index]] = False
    return matches


def occlusion_patches(cam, content, size, num_controls, rng):
    """Place a maximum-CAM square and random disjoint, nearby equal-sized controls."""
    left, top, right, bottom = content
    if min(right - left, bottom - top) < size:
        raise ValueError("occlusion patch does not fit inside the letterbox content")
    integral = cv2.integral(cam[top:bottom, left:right], sdepth=cv2.CV_64F)
    totals = integral[size:, size:] - integral[:-size, size:]
    totals -= integral[size:, :-size] - integral[:-size, :-size]
    y, x = np.unravel_index(np.argmax(totals), totals.shape)
    if totals[y, x] <= 0:
        raise ValueError("Grad-CAM has no positive attribution")

    dy, dx = np.ogrid[-2 * size:2 * size + 1, -2 * size:2 * size + 1]
    candidates = (
        ((abs(dx) >= size) | (abs(dy) >= size))
        & (dy**2 + dx**2 <= (2 * size)**2)
        & (x + dx >= 0) & (x + dx < totals.shape[1])
        & (y + dy >= 0) & (y + dy < totals.shape[0])
    )
    locations = np.argwhere(candidates) - 2 * size
    if len(locations) < num_controls:
        raise ValueError("not enough nearby control locations within the image")
    selection = rng.choice(len(locations), size=num_controls, replace=False)

    def bounds(px, py):
        return int(left + px), int(top + py), int(left + px + size), int(top + py + size)

    return bounds(x, y), [bounds(x + dx, y + dy) for dy, dx in locations[selection]]


def load_frame(path, imgsz):
    original = cv2.imread(str(path))
    if original is None:
        raise ValueError(f"cannot decode test image {path}")
    h, w = original.shape[:2]
    image = LetterBox(new_shape=(imgsz, imgsz))(image=original)
    ratio = imgsz / max(h, w)
    resized_w, resized_h = round(w * ratio), round(h * ratio)
    left, top = round((imgsz - resized_w) / 2 - 0.1), round((imgsz - resized_h) / 2 - 0.1)
    content = left, top, left + resized_w, top + resized_h
    label_path = path.parents[2] / "labels" / "test" / path.with_suffix(".txt").name
    labels = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            cls, cx, cy, bw, bh = map(float, line.split())
            if cls not in CLASSES or bw <= 0 or bh <= 0 or not np.isfinite([cx, cy, bw, bh]).all():
                raise ValueError(f"invalid test annotation in {label_path}")
            labels.append([
                left + (cx - bw / 2) * resized_w, top + (cy - bh / 2) * resized_h,
                left + (cx + bw / 2) * resized_w, top + (cy + bh / 2) * resized_h, cls,
            ])
    targets = np.array(labels, dtype=np.float64).reshape(-1, 5)
    clip_boxes(targets, content)
    return Frame(path, label_path, image, content, (h, w), targets)


def clip_boxes(detections, content):
    left, top, right, bottom = content
    detections[:, [0, 2]] = detections[:, [0, 2]].clip(left, right)
    detections[:, [1, 3]] = detections[:, [1, 3]].clip(top, bottom)


def image_tensor(images, device):
    bgr = np.stack(images)
    rgb_chw = np.ascontiguousarray(bgr[..., ::-1].transpose(0, 3, 1, 2))
    return torch.from_numpy(rgb_chw).to(device=device, dtype=torch.float32).div_(255)


def detect(predictions):
    results, anchors = non_max_suppression(
        predictions.detach(), PREDICT["conf"], PREDICT["iou"], nc=len(CLASSES),
        max_det=PREDICT["max_det"], return_idxs=True,
    )
    return [(boxes.cpu().numpy(), ids.cpu().numpy()) for boxes, ids in zip(results, anchors)]


def grad_cam(score, features, anchor, imgsz):
    offset = 0
    for feature in features:
        end = offset + math.prod(feature.shape[-2:])
        if offset <= anchor < end:
            gradient, = torch.autograd.grad(score, feature)
            weights = gradient.mean(dim=(2, 3), keepdim=True)
            cam = (weights * feature).sum(dim=1).relu()[0].detach().cpu().numpy()
            if not np.isfinite(cam).all():
                raise ValueError("nonfinite Grad-CAM")
            stride = imgsz // feature.shape[-1]
            return cv2.resize(cam, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR), stride
        offset = end
    raise ValueError(f"anchor {anchor} is outside the feature pyramid")


def verify_predictor(frame, detections, official, args):
    original = cv2.imread(str(frame.path))
    official_result = official.predict(original, imgsz=args.imgsz, device=args.device, **PREDICT)[0]
    torch.testing.assert_close(
        image_tensor([frame.image], args.device), official.predictor.preprocess([original]),
        atol=0, rtol=0,
    )
    official_boxes = official_result.boxes.data.cpu()
    actual = torch.from_numpy(detections.copy())
    scale_boxes((args.imgsz, args.imgsz), actual[:, :4], frame.original_shape)
    torch.testing.assert_close(actual[:, 5], official_boxes[:, 5])
    torch.testing.assert_close(actual[:, 4], official_boxes[:, 4], atol=0.0001, rtol=0)
    torch.testing.assert_close(actual[:, :4], official_boxes[:, :4], atol=0.15, rtol=0)


def survey(model, paths, args):
    # Each stratum takes the first distinct frames in seeded random order. Keep at most
    # one (highest-confidence) box per class and outcome per image.
    samples, counts = defaultdict(list), defaultdict(Counter)
    with ThreadPoolExecutor(max_workers=args.workers) as readers, torch.no_grad():
        checked = 0
        for group in batched(paths, args.batch):
            frames = list(readers.map(lambda path: load_frame(path, args.imgsz), group))
            predictions, _ = model(image_tensor([frame.image for frame in frames], args.device))
            for frame, (boxes, anchors) in zip(frames, detect(predictions), strict=True):
                clip_boxes(boxes, frame.content)
                matches = match_predictions(boxes, frame.labels)
                matched_labels = set(matches[matches >= 0])
                for label_index, label in enumerate(frame.labels):
                    count = counts[CLASSES[int(label[4])]]
                    count["annotations"] += 1
                    count["FN"] += label_index not in matched_labels
                seen = set()
                for index in np.argsort(-boxes[:, 4], kind="stable"):
                    match = matches[index]
                    case = Case(
                        frame.path, boxes[index].copy(), int(anchors[index]),
                        frame.labels[match].copy() if match >= 0 else None,
                    )
                    name, outcome = case.group
                    counts[name][outcome] += 1
                    if case.group not in seen and len(samples[case.group]) < args.per_stratum:
                        samples[case.group].append(case)
                    seen.add(case.group)
            checked += len(frames)
            if checked % (10 * args.batch) == 0 or checked == len(paths):
                print(f"Survey {checked}/{len(paths)}", flush=True)
    return samples, counts


def masked_images(image, patches, content):
    left, top, right, bottom = content
    blurred = cv2.GaussianBlur(image[top:bottom, left:right], (0, 0), BLUR_SIGMA)
    images = []
    for x1, y1, x2, y2 in patches:
        variant = image.copy()
        variant[y1:y2, x1:x2] = blurred[y1-top:y2-top, x1-left:x2-left]
        images.append(variant)
    return images


def matching_detection(boxes, case):
    candidates = boxes[boxes[:, 5] == case.class_id]
    if not len(candidates):
        return {"iou": 0.0, "confidence": None, "survives": False}
    overlaps = box_iou(case.prediction, candidates)
    best = overlaps.argmax()
    return {
        "iou": float(overlaps[best]), "confidence": float(candidates[best, 4]),
        "survives": bool(overlaps[best] >= MATCH_IOU),
    }


def measure(model, official, case, args, rng, check_predict):
    frame = load_frame(case.path, args.imgsz)
    prediction, raw = model(image_tensor([frame.image], args.device).requires_grad_())
    score = raw["scores"][0, case.class_id, case.anchor]
    torch.testing.assert_close(
        score.sigmoid().detach().cpu(), torch.tensor(case.prediction[4]), atol=0.0001, rtol=0,
    )
    cam, stride = grad_cam(score, raw["feats"], case.anchor, args.imgsz)
    del raw
    if check_predict:
        verify_predictor(frame, detect(prediction)[0][0], official, args)
    original_scores = prediction[0, 4:, case.anchor].detach().cpu().tolist()
    del prediction, score
    row = {
        "image": case.path.name, "image_sha256": sha256(case.path),
        "annotation_sha256": sha256(frame.label_path), "original_shape_hw": frame.original_shape,
        "content_xyxy": frame.content, "class": case.group[0], "outcome": case.group[1],
        "anchor": case.anchor, "feature_stride": stride,
        "box_xyxy": case.prediction[:4].tolist(),
        "annotation_xyxy": None if case.annotation is None else case.annotation[:4].tolist(),
        "original_scores": dict(zip(CLASSES.values(), original_scores, strict=True)),
    }
    left, top, right, bottom = frame.content
    if not np.any(cam[top:bottom, left:right] > 0):
        return row | {"status": "zero_cam"}, None
    target, controls = occlusion_patches(cam, frame.content, args.patch, args.controls, rng)
    patches = [target, *controls]
    variants = masked_images(frame.image, patches, frame.content)
    perturbations = []
    with torch.no_grad():
        for subbatch in batched(variants, args.batch):
            predictions, _ = model(image_tensor(subbatch, args.device))
            scores = predictions[:, 4 + case.class_id, case.anchor].cpu().numpy()
            for score, (boxes, _) in zip(scores, detect(predictions), strict=True):
                clip_boxes(boxes, frame.content)
                perturbations.append({
                    "fixed_anchor_score": float(score),
                    "drop_pp": 100 * (original_scores[case.class_id] - float(score)),
                    **matching_detection(boxes, case),
                })
    for result, patch in zip(perturbations, patches, strict=True):
        result["patch_xyxy"] = patch
    return row | {
        "status": "measured", "target": perturbations[0], "controls": perturbations[1:],
        "control_mean_drop_pp": float(np.mean([item["drop_pp"] for item in perturbations[1:]])),
    }, (frame, cam, variants)


def summary(rows, seed):
    stats = []
    for name in CLASSES.values():
        for outcome in ("TP", "FP"):
            cohort = [row for row in rows if row["class"] == name and row["outcome"] == outcome]
            ok = [row for row in cohort if row["status"] == "measured"]
            result = dict(class_name=name, outcome=outcome, sampled=len(cohort), measured=len(ok))
            if ok:
                target = np.array([row["target"]["drop_pp"] for row in ok])
                control = np.array([row["control_mean_drop_pp"] for row in ok])
                paired = target - control
                bootstrap = np.random.default_rng(seed).choice(
                    paired, size=(10_000, len(paired)), replace=True
                ).mean(axis=1)
                result |= {
                    "target_mean_drop_pp": float(target.mean()),
                    "control_mean_drop_pp": float(control.mean()),
                    "paired_mean_extra_drop_pp": float(paired.mean()),
                    "paired_95pct_bootstrap_ci_pp": np.quantile(bootstrap, [0.025, 0.975]).tolist()
                    if len(ok) > 1 else None,
                    "target_GT_control_count": int((paired > 0).sum()),
                    "target_box_lost_count": sum(not row["target"]["survives"] for row in ok),
                    "control_box_lost_rate": float(np.mean([
                        not item["survives"] for row in ok for item in row["controls"]
                    ])),
                }
            stats.append(result)
    return stats


def draw_example(case, row, preview, output):
    frame, cam, variants = preview
    left, top, right, bottom = frame.content
    image = frame.image[top:bottom, left:right]
    values = cam[top:bottom, left:right]
    heat = cv2.applyColorMap(np.uint8(255 * values / values.max()), cv2.COLORMAP_INFERNO)
    opacity = (0.62 * values / values.max())[..., None]
    overlay = np.uint8((1 - opacity) * image + opacity * heat)
    controls = row["controls"]
    control_index = int(np.argmin(np.abs(
        [item["drop_pp"] - row["control_mean_drop_pp"] for item in controls]
    )))
    reference = controls[control_index]
    columns = [
        ("Source + annotations", image, None),
        ("Box-specific Grad-CAM", overlay, None),
        (f"Blur high-CAM | {row['target']['drop_pp']:+.1f} pp drop",
         variants[0][top:bottom, left:right], row["target"]["patch_xyxy"]),
        (f"Blur nearby control | {reference['drop_pp']:+.1f} pp drop",
         variants[control_index + 1][top:bottom, left:right], reference["patch_xyxy"]),
    ]
    panel, gap, header = 320, 10, 58
    width, height = right - left, bottom - top
    scale = min(panel / width, 250 / height)
    plot_w, plot_h = round(width * scale), round(height * scale)
    sheet = Image.new("RGB", (4 * panel + 5 * gap, header + plot_h + 29), "#111827")
    draw = ImageDraw.Draw(sheet)
    title = ImageFont.load_default(size=18)
    font = ImageFont.load_default(size=14)
    draw.text(
        (gap, 7),
        f"{case.path.name}  |  {row['class']}  |  {row['outcome']}  |  "
        f"confidence {case.prediction[4]:.3f}  |  feature stride {row['feature_stride']}",
        font=title, fill="white",
    )

    def draw_box(box, color, stroke, x0):
        x1, y1, x2, y2 = box
        draw.rectangle(
            (x0 + (x1-left) * scale, header + (y1-top) * scale,
             x0 + (x2-left) * scale, header + (y2-top) * scale),
            outline=color, width=stroke,
        )

    for i, (label, panel_image, patch) in enumerate(columns):
        x0 = gap + i * (panel + gap) + (panel - plot_w) // 2
        draw.text((gap + i * (panel + gap), 35), label, font=font, fill="white")
        rgb = Image.fromarray(cv2.cvtColor(panel_image, cv2.COLOR_BGR2RGB))
        sheet.paste(rgb.resize((plot_w, plot_h), Image.Resampling.LANCZOS), (x0, header))
        if i == 0:
            for annotation in frame.labels:
                draw_box(annotation[:4], "#3ef29b" if annotation[4] == case.class_id else "#99aabb",
                         2, x0)
        else:
            draw_box(case.prediction[:4], "#4de9ff", 2, x0)
        if patch is not None:
            draw_box(patch, "#fce46b", 2, x0)
    draw.text(
        (gap, header + plot_h + 7),
        "Green: target-class annotation  |  Gray: other annotation  |  "
        "Cyan: original prediction  |  Yellow: blurred patch  |  Bright: positive attribution",
        font=font, fill="#dbeafe",
    )
    sheet.save(output)


def write_results(output, metadata, rows):
    (output / "results.json").write_text(
        json.dumps(metadata | {"cases": rows}, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    fields = [
        "image", "class", "outcome", "status", "anchor", "feature_stride", "original_score",
        "target_drop_pp", "control_mean_drop_pp", "extra_drop_pp", "target_box_survives",
        "target_box_iou", "control_box_survival_rate",
    ]
    with (output / "cases.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            values = {key: row[key] for key in fields if key in row}
            values["original_score"] = row["original_scores"][row["class"]]
            if row["status"] == "measured":
                target, drop = row["target"], row["control_mean_drop_pp"]
                values |= {
                    "target_drop_pp": target["drop_pp"], "extra_drop_pp": target["drop_pp"] - drop,
                    "target_box_survives": target["survives"], "target_box_iou": target["iou"],
                    "control_box_survival_rate": np.mean([item["survives"] for item in row["controls"]]),
                }
            writer.writerow(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("backend/models/detector/best.pt"))
    parser.add_argument("--dataset", type=Path, default=Path("data/CUBIT-Det/prepared/yolo_v1"))
    parser.add_argument("--split-list", type=Path, default=Path("data/CUBIT-Det/test.txt"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patch", type=int, default=96)
    parser.add_argument("--controls", type=int, default=4)
    parser.add_argument("--per-stratum", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scan-limit", type=int, help="Limit the seeded test scan for a smoke run")
    args = parser.parse_args()
    if args.imgsz % 32 or min(args.imgsz, args.patch, args.controls, args.per_stratum,
                             args.workers, args.batch) < 1 or args.seed < 0:
        parser.error("use a positive stride-aligned image size and positive experiment settings")
    if args.patch > args.imgsz or (args.scan_limit is not None and args.scan_limit < 1):
        parser.error("patch must fit in the image and scan limit must be positive")
    expected = args.split_list.read_text(encoding="utf-8").split()
    paths = sorted((args.dataset / "images" / "test").glob("*.jpg"))
    if not paths or len(paths) != len(expected) or {path.stem for path in paths} != set(expected):
        parser.error("prepared test image IDs do not match the official test split list")
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    rng = np.random.default_rng(args.seed)
    rng.shuffle(paths)
    paths = paths[:args.scan_limit]
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(args.workers)
    elif device.type == "cuda":
        torch.backends.cudnn.conv.fp32_precision = "ieee"
    official = YOLO(str(args.weights))
    model = official.model.float().eval()
    if official.task != "detect" or model.names != CLASSES or model.model[-1].end2end:
        parser.error("expected a YOLO11 detection checkpoint with standard three-class NMS")
    # Fuse on CPU before device transfer, in the same order as the native predictor.
    model.fuse(verbose=False).to(device).requires_grad_(False)
    official = YOLO(str(args.weights))
    samples, counts = survey(model, paths, args)
    metadata = {
        "checkpoint": str(args.weights), "checkpoint_sha256": sha256(args.weights),
        "split_list": str(args.split_list), "split_list_sha256": sha256(args.split_list),
        "dataset": str(args.dataset), "images_scanned": len(paths), "split_size": len(expected),
        "settings": vars(args) | {
            "weights": str(args.weights), "dataset": str(args.dataset),
            "split_list": str(args.split_list), "output": str(args.output), **PREDICT,
            "match_iou": MATCH_IOU, "blur_sigma_input_px": BLUR_SIGMA, "cuda_conv_precision": "ieee",
        },
        "versions": {"torch": torch.__version__, "ultralytics": ultralytics.__version__,
                     "opencv": cv2.__version__, "numpy": np.__version__},
        "survey": counts, "native_predict_parity_images": [],
    }
    rows = []
    for group in sorted(samples):
        example = False
        for index, case in enumerate(samples[group]):
            row, preview = measure(model, official, case, args, rng, index == 0)
            if index == 0:
                metadata["native_predict_parity_images"].append(case.path.name)
            if preview is not None and not example:
                filename = f"{group[0]}-{group[1].lower()}.png"
                draw_example(case, row, preview, args.output / filename)
                row["preview"] = filename
                example = True
            rows.append(row)
        print(f"Explained {len(samples[group])} {group[0]} {group[1]} boxes", flush=True)
    metadata["summary"] = summary(rows, args.seed)
    write_results(args.output, metadata, rows)
    print(f"Saved {len(rows)} cases to {args.output}", flush=True)


if __name__ == "__main__":
    main()
