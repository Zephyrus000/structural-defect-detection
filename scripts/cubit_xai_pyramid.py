"""Attribute the same candidate at each causally upstream Detect input."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from audit_cubit_xai import load_run
from cubit_xai_methods import (
    attribution,
    cluster_stats,
    patch_choices,
    perturbed_patch,
    project_cam,
)
from explain_cubit_detections import BLUR_SIGMA, CLASSES, Case, image_tensor, load_frame
from validate_cubit_xai import METHODS, plt, score_states, show_panel


def sweep_target(model, frame, record, args, example):
    class_id = tuple(CLASSES.values()).index(record["class"])
    case = Case(
        frame.path, np.array(record["box_xyxy"]+[record["original_scores"][record["class"]],class_id]),
        record["anchor"], None,
    )
    _, raw = model(image_tensor([frame.image], args.device).requires_grad_())
    features = raw["feats"]
    logit = raw["scores"][0,class_id,case.anchor]
    gradients = torch.autograd.grad(logit, features, allow_unused=True)
    left,top,right,bottom = frame.content
    blurred = frame.image.copy()
    region = blurred[top:bottom,left:right]
    region[:] = cv2.GaussianBlur(region,(0,0),BLUR_SIGMA)
    maps = {}
    patches = []
    for feature,gradient in zip(features,gradients,strict=True):
        stride = frame.image.shape[1]//feature.shape[-1]
        if gradient is None or gradient.abs().max() == 0:
            continue
        shortest = np.min(case.prediction[2:4]-case.prediction[:2])
        sigma = float(np.clip(shortest/(6*stride),0.6,2.0))
        cams = attribution(feature,gradient,sigma)
        maps[stride] = {}
        for method, grid in cams.items():
            cam = project_cam(grid,frame.image.shape[:2],frame.content)
            maps[stride][method] = cam
            regions = patch_choices(cam,frame.content,case.prediction[:4],96,
                                    np.random.default_rng(args.seed))
            patches.extend((stride,method,role,rect) for role,rect in regions
                           if role in ("high","random_nearby"))
    assert record["feature_stride"] in maps
    states = [("original",frame.image)] + [
        (p,perturbed_patch(frame.image,blurred,p)) for p in dict.fromkeys(p[-1] for p in patches)
    ]
    values = dict(score_states(model,frame,case,states,args))
    effects = defaultdict(lambda: defaultdict(list))
    trials = []
    for stride,method,role,rect in patches:
        measurement = values[rect]
        drop = 100*(values["original"]["confidence"]-measurement["confidence"])
        effects[stride,method][role].append(drop)
        trials.append({"attribution_stride":stride,"method":method,"role":role,"xyxy":rect,
                       "drop_pp":drop,"measurement":measurement})
    if example:
        fig,axes = plt.subplots(len(maps),3,figsize=(11,3*len(maps)),layout="constrained",squeeze=False)
        for columns,(stride,cams) in zip(axes,maps.items(),strict=True):
            for axis,method in zip(columns,METHODS,strict=True):
                show_panel(axis,frame.image,frame.content,case.prediction[:4],
                           f"{method} at stride {stride}",cams[method])
        fig.suptitle(f"{frame.path.name} | fixed {record['class']} target at stride "
                     f"{record['feature_stride']} | anchor {case.anchor}")
        fig.savefig(args.output/"pyramid-example.png",dpi=135)
        plt.close(fig)
    available = [{"attribution_stride":s,"grid_shape":[960//s,960//s],
                  "method":m,"positive":bool(c.max()>0)} for s,ms in maps.items() for m,c in ms.items()]
    contrasts = {
        f"{stride}/{method}": roles["high"][0]-float(np.mean(roles["random_nearby"]))
        for (stride,method),roles in effects.items() if "random_nearby" in roles
    }
    return {
        "image":frame.path.name,"class":record["class"],"outcome":record["outcome"],
        "anchor":case.anchor,"detection_stride":record["feature_stride"],"maps":available,
        "original":values["original"],"patches":trials,"paired_pp":contrasts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--batch",type=int,default=12)
    parser.add_argument("--seed",type=int,default=42)
    args = parser.parse_args()
    run,model = load_run(args.baseline,args.device)
    args.output.mkdir(parents=True,exist_ok=False)
    chosen = Counter()
    rows = []
    observations = defaultdict(list)
    example = False
    for record in run["cases"]:
        stride = record["feature_stride"]
        stratum = record["class"], record["outcome"], stride
        if chosen[stratum]>=2:
            continue
        chosen[stratum]+=1
        frame = load_frame(Path(run["dataset"])/"images/test"/record["image"],run["settings"]["imgsz"])
        draw = stride==32 and not example
        row = sweep_target(model,frame,record,args,draw)
        example |= draw
        rows.append(row)
        for key,value in row["paired_pp"].items():
            layer,method = key.split("/")
            observations[f"{stride}/{layer}/{method}"].append((row["image"],value))
            native = row["paired_pp"].get(f"{stride}/{method}")
            if native is not None and int(layer)!=stride:
                observations[f"{stride}/{layer}/{method}/minus_native"].append((row["image"],value-native))
    output = {"rows":rows,"stats":{k:cluster_stats(v) for k,v in observations.items()}}
    (args.output/"pyramid.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",
                                            encoding="utf-8")
    print(f"Measured valid upstream layers for {len(rows)} fixed detections")


if __name__ == "__main__":
    main()
