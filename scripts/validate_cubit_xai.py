"""Compare box attribution and perturbations on a frozen CUBIT-Det cohort."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import batched, chain
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
from audit_cubit_xai import load_run
from cubit_xai_methods import (
    FRACTIONS,
    adaptive_patch,
    attribution,
    cluster_stats,
    curve_inputs,
    curve_orders,
    patch_choices,
    patch_overlap,
    perturbed_patch,
    project_cam,
    spatial_metrics,
)
from explain_cubit_detections import (
    BLUR_SIGMA,
    CLASSES,
    MATCH_IOU,
    Case,
    box_iou,
    clip_boxes,
    detect,
    image_tensor,
    load_frame,
    match_predictions,
    matching_detection,
    sha256,
)
from ultralytics.utils.ops import xywh2xyxy

matplotlib.use("Agg")
from matplotlib import pyplot as plt

METHODS = ("gradcam", "hirescam", "odam")
SCALES = (48, 96, 192, "adaptive")


def feature_at(features, anchor):
    for feature in features:
        count = feature.shape[-2] * feature.shape[-1]
        if anchor < count:
            return feature
        anchor -= count
    raise ValueError("invalid pyramid index")


def target_maps(scores, feature, frame, box):
    stride = frame.image.shape[1] // feature.shape[-1]
    extent = np.asarray(box[2:4]) - box[:2]
    sigma = float(np.clip(np.min(extent) / (6*stride), 0.6, 2.0))
    maps = {}
    for target, scalar in scores.items():
        gradient, = torch.autograd.grad(scalar, feature, retain_graph=True)
        grids = attribution(feature, gradient, sigma)
        selected = grids if target == "class" else {"odam": grids["odam"]}
        maps[target] = {
            method: project_cam(grid, frame.image.shape[:2], frame.content)
            for method, grid in selected.items()
        }
    return maps, stride, sigma, list(feature.shape[-2:])


def taxonomy(case, labels):
    if case.annotation is not None:
        return "matched"
    if not len(labels):
        return "background_candidate"
    overlap = box_iou(case.prediction[:4], labels[:, :4])
    same = labels[:, 4] == case.class_id
    if np.any(same & (overlap >= MATCH_IOU)):
        return "duplicate"
    if np.any(~same & (overlap >= MATCH_IOU)):
        return "class_disagreement"
    if np.any(same & (overlap >= 0.10)):
        return "localization_candidate"
    return "background_or_unannotated"


def score_states(model, frame, case, states, args):
    with torch.no_grad():
        for batch in batched(states, args.batch):
            pred, raw = model(image_tensor([image for _, image in batch], args.device))
            candidate = raw["scores"][:, case.class_id, case.anchor]
            logits = candidate.cpu().numpy()
            confidences = candidate.sigmoid().cpu().numpy()
            raw_boxes = xywh2xyxy(pred[:, :4, case.anchor]).cpu().numpy()
            clip_boxes(raw_boxes, frame.content)
            for (key, _), logit, confidence, raw_box, (boxes, _) in zip(
                batch, logits, confidences, raw_boxes, detect(pred), strict=True
            ):
                clip_boxes(boxes, frame.content)
                post = matching_detection(boxes, case)
                preserved = float(post["confidence"] * post["iou"]) if post["survives"] else 0.0
                yield key, {
                    "logit": float(logit), "confidence": float(confidence),
                    "fixed_box_xyxy": raw_box.tolist(),
                    "fixed_box_iou": float(box_iou(case.prediction[:4], raw_box[None])[0]),
                    "post_nms": post, "preservation": preserved,
                }


def drise(model, frame, case, original_probs, args, seed):
    rng = np.random.default_rng(seed)
    left, top, right, bottom = frame.content
    h, w = bottom-top, right-left
    grid = 16
    cell_h, cell_w = int(np.ceil(h/grid)), int(np.ceil(w/grid))
    reference = original_probs / np.linalg.norm(original_probs)
    cam = np.zeros(frame.image.shape[:2], np.float32)

    def masks():
        for _ in range(args.drise_masks):
            coarse = (rng.random((grid, grid)) < 0.5).astype(np.float32)
            expanded = cv2.resize(coarse, ((grid+1)*cell_w, (grid+1)*cell_h),
                                  interpolation=cv2.INTER_LINEAR)
            dy, dx = rng.integers(cell_h), rng.integers(cell_w)
            mask = expanded[dy:dy+h, dx:dx+w]
            masked = frame.image.copy()
            region = masked[top:bottom,left:right]
            region[:] = np.rint(region * mask[...,None]).astype(np.uint8)
            yield mask, masked

    with torch.no_grad():
        for batch in batched(masks(), args.batch):
            pred, _ = model(image_tensor([image for _, image in batch], args.device))
            probs = pred[:,4:,:].cpu().numpy()
            for i, ((mask, _), (boxes, ids)) in enumerate(zip(batch, detect(pred), strict=True)):
                if len(ids):
                    clip_boxes(boxes, frame.content)
                    vectors = probs[i][:, ids].T
                    cosine = (vectors @ reference) / np.linalg.norm(vectors, axis=1)
                    cam[top:bottom,left:right] += mask * np.max(
                        cosine * box_iou(case.prediction[:4], boxes[:,:4])
                    )
    return project_cam(cam, frame.image.shape[:2], frame.content)


def instance_pair(pred, raw, frame, case, cams):
    boxes, anchors = detect(pred)[0]
    clip_boxes(boxes, frame.content)
    matches = match_predictions(boxes, frame.labels)
    eligible = np.flatnonzero(
        (matches >= 0) & (boxes[:, 5] == case.class_id)
        & (anchors != case.anchor) & (box_iou(case.prediction[:4], boxes[:,:4]) < 0.10)
    )
    if not eligible.size or case.annotation is None:
        return {}, None
    j = eligible[0]
    anchor = int(anchors[j])
    score = raw["scores"][0, case.class_id, anchor]
    peer_annotation = frame.labels[matches[j], :4]
    peer, stride, _, _ = target_maps({"class": score}, feature_at(raw["feats"], anchor),
                                    frame, boxes[j,:4])
    values = {}
    for method, peer_map in peer["class"].items():
        current = cams[method]
        if current.max() > 0 and peer_map.max() > 0:
            own = spatial_metrics(current, frame.content, case.annotation[:4])
            other = spatial_metrics(current, frame.content, peer_annotation)
            peer_own = spatial_metrics(peer_map, frame.content, peer_annotation)
            peer_other = spatial_metrics(peer_map, frame.content, case.annotation[:4])
            values[method] = {
                "mean_own_minus_other_energy": float((own["energy_ratio"] - other["energy_ratio"]
                    + peer_own["energy_ratio"] - peer_other["energy_ratio"]) / 2),
                "map_cosine": float(np.vdot(current, peer_map)
                    / (np.linalg.norm(current) * np.linalg.norm(peer_map))),
            }
    return {"peer_anchor": anchor, "peer_stride": stride, "peer_box": boxes[j,:4].tolist(),
            "methods": values}, peer["class"]


def compare_case(model, frame, row, args, group_example, seed):
    cls = next(key for key, name in CLASSES.items() if name == row["class"])
    case = Case(frame.path, np.array(row["box_xyxy"] + [row["original_scores"][row["class"]], cls]),
                row["anchor"], None if row["annotation_xyxy"] is None
                else np.array(row["annotation_xyxy"]))
    pred, raw = model(image_tensor([frame.image], args.device).requires_grad_())
    anchor = case.anchor
    logit = raw["scores"][0, cls, anchor]
    corners = xywh2xyxy(pred[0, :4, anchor][None])[0]
    scores = {"class": logit} | dict(zip(("left","top","right","bottom"), corners, strict=True))
    maps, stride, sigma, shape = target_maps(scores, feature_at(raw["feats"], anchor),
                                            frame, case.prediction[:4])
    assert stride == row["feature_stride"]
    cams = maps["class"]
    original_probs = pred[0,4:,anchor].detach().cpu().numpy()
    assert abs(float(original_probs[cls]) - case.prediction[4]) < 1e-4
    pair, peer_maps = instance_pair(pred, raw, frame, case, cams)
    base_logit = float(logit.detach())
    del pred, raw, scores, corners, logit
    if group_example and args.drise_masks:
        cams["drise"] = drise(model, frame, case, original_probs, args, seed)
    left, top, right, bottom = frame.content
    blurred = frame.image.copy()
    region = blurred[top:bottom,left:right]
    region[:] = cv2.GaussianBlur(region, (0, 0), BLUR_SIGMA)
    available = {name: cam for name, cam in cams.items() if cam.max() > 0}
    patches = []
    for method, cam in available.items():
        for scale in SCALES:
            side = adaptive_patch(case.prediction[:4]) if scale == "adaptive" else int(scale)
            for role, patch in patch_choices(cam, frame.content, case.prediction[:4],
                                             side, np.random.default_rng(seed + side)):
                area = side * side
                patches.append({
                    "method": method, "scale": str(scale), "role": role, "xyxy": patch,
                    "area_px": area, "valid_coverage": 1.0,
                    "fraction_content": area / ((right-left)*(bottom-top)),
                    "patch_in_target_box_fraction": patch_overlap(patch, case.prediction[:4]),
                    "cam_mean": float(cam[patch[1]:patch[3],patch[0]:patch[2]].mean()),
                })
    patch_ids = dict.fromkeys(p["xyxy"] for p in patches)
    orders = curve_orders(available, frame.content, seed)
    states = chain(
        [("original", frame.image), ("blurred", blurred)],
        ((p, perturbed_patch(frame.image, blurred, p)) for p in patch_ids),
        curve_inputs(frame.image, blurred, frame.content, orders),
    )
    results = dict(score_states(model, frame, case, states, args))
    original = results["original"]
    assert abs(original["logit"] - base_logit) < 0.001
    for p in patches:
        p |= results[p["xyxy"]]
        p["logit_drop"] = original["logit"] - p["logit"]
        p["drop_pp"] = 100 * (original["confidence"] - p["confidence"])
    curves = {}
    for name, order in orders.items():
        counts = [round(f * len(order)) for f in FRACTIONS]
        endpoints = [original, results["blurred"]]
        interior = [results[(name, j, count)] for j, count in enumerate(counts[1:-1], 1)]
        curves[name] = [endpoints[0], *interior, endpoints[1]]
    auc = {}
    for method in available:
        high, low = curves[f"{method}/high"], curves[f"{method}/low"]
        random = curves["random"]
        auc[method] = {}
        for metric in ("confidence", "preservation"):
            def area(points):
                return float(np.trapezoid([p[metric] for p in points], FRACTIONS))

            auc[method][metric] = {
                "deletion_high": area(high), "deletion_low": area(low), "deletion_random": area(random),
                "insertion_high": area(low[::-1]), "insertion_low": area(high[::-1]),
                "insertion_random": area(random[::-1]),
            }
    row = row | {
        "grid_shape": shape, "target_layer": f"Detect input P{int(np.log2(stride))}",
        "classification_target": "pre-sigmoid class logit", "odam_sigma_cells": sigma,
        "error_type": taxonomy(case, frame.labels), "original": original, "patches": patches,
        "curves": curves, "curve_auc": auc, "curve_budget_px": counts, "instance_pair": pair,
        "class_maps": {m: spatial_metrics(c, frame.content, row["annotation_xyxy"])
                       for m,c in cams.items()},
        "localization_maps": {target: spatial_metrics(c["odam"], frame.content, row["annotation_xyxy"])
                              for target,c in maps.items() if target != "class"},
    }
    if group_example:
        draw_case(frame, case, row, maps, blurred, args.output)
    if peer_maps is not None and not (args.output / f"instances-{row['class']}.png").exists():
        fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
        for axis, (method, cam) in zip(axes[0], ((m,cams[m]) for m in METHODS), strict=True):
            show_panel(axis, frame.image, frame.content, case.prediction[:4], method, cam)
        for axis, method in zip(axes[1], METHODS, strict=True):
            show_panel(axis, frame.image, frame.content, pair["peer_box"], method+" / peer",
                       peer_maps[method])
        fig.suptitle(f"{frame.path.name} | two matched {row['class']} detections")
        fig.savefig(args.output / f"instances-{row['class']}.png", dpi=130)
        plt.close(fig)
    return row


def show_panel(ax, image, content, box, title, cam=None, patch=None, labels=None):
    from matplotlib.patches import Rectangle

    left, top, right, bottom = content
    ax.imshow(cv2.cvtColor(image[top:bottom,left:right], cv2.COLOR_BGR2RGB))
    if cam is not None:
        a = cam[top:bottom,left:right]
        ax.imshow(a, cmap="inferno", alpha=0.7*a, vmin=0, vmax=1)
        if not np.any(a):
            title += " / no positive map"
    areas = [] if box is None else [(box,"cyan")]
    if labels is not None:
        areas.extend((label[:4], "lime") for label in labels)
    if patch is not None:
        areas.append((patch,"yellow"))
    for (x1,y1,x2,y2), color in areas:
        ax.add_patch(Rectangle((x1-left,y1-top),x2-x1,y2-y1,
                               fill=False,edgecolor=color,linewidth=1.2))
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def draw_case(frame, case, row, maps, blurred, output):
    fig, axes = plt.subplots(3, 4, figsize=(15, 10), layout="constrained")
    axes = axes.ravel()
    cams = maps["class"]
    box = case.prediction[:4]
    show_panel(axes[0], frame.image, frame.content, None, "Original + annotations", labels=frame.labels)
    for ax, method in zip(axes[1:5], (*METHODS, "drise"), strict=True):
        if method in cams:
            show_panel(ax, frame.image, frame.content, box, method, cams[method])
        else:
            ax.axis("off")
    patches = [p for p in row["patches"] if p["method"] == "gradcam" and p["scale"] == "96"]
    for ax, role in zip(axes[5:9], ("high","random_nearby","low","background"), strict=True):
        candidate = next((p for p in patches if p["role"] == role), None)
        if candidate is None:
            ax.text(0.5,0.5, f"{role} unavailable", ha="center")
            ax.axis("off")
        else:
            p = candidate["xyxy"]
            show_panel(ax, perturbed_patch(frame.image,blurred,p), frame.content, box,
                       f"{role} | drop {candidate['drop_pp']:+.1f} pp", patch=p)
    for ax, target in zip(axes[9:], ("left", "right", "bottom"), strict=True):
        show_panel(ax, frame.image, frame.content, box, f"ODAM / {target} boundary", maps[target]["odam"])
    fig.suptitle(f"{frame.path.name} | {row['class']} {row['outcome']} | anchor {row['anchor']} "
                 f"| stride {row['feature_stride']} | cyan: selected box")
    fig.savefig(output / f"{row['class']}-{row['outcome']}.png", dpi=130)
    plt.close(fig)


def aggregate(rows, output):
    effects = defaultdict(list)
    coverage = defaultdict(lambda: [0,0])
    curves = defaultdict(list)
    failures = Counter((row["class"],row["error_type"]) for row in rows)
    for row in rows:
        strata = [
            ("all",), ("class",row["class"]), ("outcome",row["outcome"]),
            ("class_outcome",row["class"],row["outcome"]), ("stride",str(row["feature_stride"])),
        ]
        for s in strata:
            for method, spatial in row["class_maps"].items():
                totals = coverage[(*s, method)]
                totals[0] += 1
                totals[1] += spatial["available"]
                for key in ("energy_ratio","area_normalized_energy","pointing_hit","positive_area_fraction"):
                    if spatial.get(key) is not None:
                        effects[("spatial",*s,method,key)].append((row["image"],float(spatial[key])))
        pooled = defaultdict(list)
        for p in row["patches"]:
            pooled[(p["method"],p["scale"],p["role"])].append(p)
        paired = {}
        for method in row["class_maps"]:
            for scale in map(str,SCALES):
                high = pooled[method,scale,"high"]
                if not high:
                    continue
                for role in ("random_nearby","low","background"):
                    controls = pooled[method,scale,role]
                    if not controls:
                        continue
                    for metric, key in (("A_drop_pp","drop_pp"),("A_logit_drop","logit_drop"),
                                        ("B_preservation_loss","preservation")):
                        sign = -1 if key == "preservation" else 1
                        effect = sign * (high[0][key] - np.mean([c[key] for c in controls]))
                        for s in strata:
                            effects[("patch",*s,method,scale,role,metric)].append((row["image"],effect))
                        paired[(method,scale,role,metric)] = effect
                for role in ("high","random_nearby","low","background"):
                    values = pooled[method,scale,role]
                    if values:
                        for key in ("drop_pp","logit_drop","preservation","patch_in_target_box_fraction"):
                            metric = np.mean([c[key] for c in values])
                            effects[("absolute","all",method,scale,role,key)].append((row["image"],metric))
                        for key in ("iou","disappeared"):
                            metric = np.mean([c["post_nms"]["iou"] if key == "iou"
                                              else not c["post_nms"]["survives"] for c in values])
                            effects[("absolute","all",method,scale,role,"post_nms_"+key)].append(
                                (row["image"],metric))
        for (method,scale,role,metric), value in paired.items():
            base = ("gradcam",scale,role,metric)
            if method != "gradcam" and base in paired:
                effects[("method_vs_gradcam","all",method,scale,role,metric)].append(
                    (row["image"],value-paired[base]))
        for method, metrics in row["curve_auc"].items():
            for metric, values in metrics.items():
                for s in strata:
                    for name, auc in values.items():
                        effects[("auc",*s,method,metric,name)].append((row["image"],auc))
                    for mode, sign in (("deletion",-1),("insertion",1)):
                        for comparator in ("low", "random"):
                            effect = sign*(values[f"{mode}_high"]-values[f"{mode}_{comparator}"])
                            effects[("auc_paired",*s,method,metric,mode,comparator)].append(
                                (row["image"],effect))
                            if method != "gradcam" and "gradcam" in row["curve_auc"]:
                                base = row["curve_auc"]["gradcam"][metric]
                                gap = sign*(base[f"{mode}_high"]-base[f"{mode}_{comparator}"])
                                effects[("auc_method_vs_gradcam",*s,method,metric,mode,comparator)].append(
                                    (row["image"],effect-gap))
            for mode, high in (("deletion", row["curves"][f"{method}/high"]),
                               ("insertion", row["curves"][f"{method}/low"][::-1])):
                random = row["curves"]["random"]
                other = row["curves"][f"{method}/low"]
                if mode == "insertion":
                    random = random[::-1]
                    other = row["curves"][f"{method}/high"][::-1]
                curves[method,mode].append((high,random,other))
        for method, pair in row["instance_pair"].get("methods", {}).items():
            for metric, value in pair.items():
                effects[("instance","all",method,metric)].append((row["image"],value))
    stats = {
        "coverage": [{"group":list(k), "sampled":v[0], "valid":v[1]} for k,v in coverage.items()],
        "sample_error_types": [{"class":k[0], "reason":k[1], "n":v} for k,v in failures.items()],
        "statistics": [{"group":list(k), **cluster_stats(v)} for k,v in sorted(effects.items())],
    }
    with (output/"statistics.json").open("w",encoding="utf-8") as file:
        json.dump(stats,file,indent=2,allow_nan=False)
    draw_curves(curves, output)
    draw_effects(effects, output)


def draw_curves(curves, output):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, layout="constrained")
    for (method,mode), entries in curves.items():
        for i, metric in enumerate(("confidence","preservation")):
            ax = axes[i,int(mode=="insertion")]
            for idx, style in enumerate(("-","--",":")):
                if idx == 1 and method != "gradcam":
                    continue
                path = np.mean([[p[metric] for p in case[idx]] for case in entries], axis=0)
                label = ("high "+method, "paired random (Grad-CAM cohort)", "low "+method)[idx]
                ax.plot(FRACTIONS,path,style,label=label,alpha=0.8,linewidth=1.3)
            ax.set(title=f"{mode.title()} / {metric}",xlabel="Fraction of valid pixels",
                   ylabel="Mean score",ylim=(0,1))
    axes[0,0].legend(fontsize=7)
    fig.savefig(output/"deletion-insertion.png",dpi=150)
    plt.close(fig)


def draw_effects(effects, output):
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.2), sharey=True, layout="constrained")
    for ax, scale in zip(axes, SCALES, strict=True):
        for j, method in enumerate(METHODS):
            result = effects.get(("patch","all",method,str(scale),"random_nearby","A_drop_pp"), [])
            if result:
                values = [v for _,v in result]
                stats = cluster_stats(result)
                ax.scatter(np.full(len(values),j),values,alpha=0.16,s=11)
                m = stats["mean"]
                if stats["ci95"]:
                    ax.vlines(j,*stats["ci95"],color="black",linewidth=2)
                ax.scatter(j,m,color="black",marker="D",s=16)
        ax.set_xticks(range(3),METHODS,rotation=20)
        ax.set_title(str(scale))
        ax.axhline(0,color="gray",linewidth=1)
    axes[0].set_ylabel("Extra confidence drop vs nearby random (pp)")
    fig.savefig(output/"paired-effects.png",dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--batch",type=int,default=12)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--per-stratum",type=int, help="First N frozen cases per class/outcome")
    parser.add_argument("--drise-masks",type=int,default=0)
    args = parser.parse_args()
    if args.batch < 1 or args.drise_masks < 0 or (args.per_stratum is not None and args.per_stratum < 1):
        parser.error("invalid batch or sample limit")
    baseline, model = load_run(args.baseline,args.device)
    args.output.mkdir(parents=True,exist_ok=False)
    counts = Counter()
    rows = []
    with (args.output/"cases.jsonl").open("w",encoding="utf-8") as file:
        for j,row in enumerate(baseline["cases"]):
            stratum = row["class"],row["outcome"]
            if args.per_stratum is not None and counts[stratum] >= args.per_stratum:
                continue
            frame = load_frame(Path(baseline["dataset"])/"images/test"/row["image"],
                               baseline["settings"]["imgsz"])
            assert sha256(frame.path) == row["image_sha256"]
            assert sha256(frame.label_path) == row["annotation_sha256"]
            result = compare_case(model,frame,row,args,counts[stratum]==0,args.seed+j)
            rows.append(result)
            file.write(json.dumps(result,allow_nan=False)+"\n")
            file.flush()
            counts[stratum] += 1
            if len(rows) % 10 == 0:
                print(f"Measured {len(rows)} boxes",flush=True)
    aggregate(rows,args.output)
    config = vars(args) | {"baseline":str(args.baseline),"output":str(args.output),
                           "cases":len(rows),"fractions":FRACTIONS.tolist(),"scales":list(SCALES),
                           "checkpoint_sha256":baseline["checkpoint_sha256"],
                           "split_list_sha256":baseline["split_list_sha256"]}
    (args.output/"config.json").write_text(json.dumps(config,indent=2)+"\n",encoding="utf-8")
    print(f"Completed {len(rows)} boxes in {args.output}",flush=True)


if __name__ == "__main__":
    main()
