"""Perturb real annotated cracks and screen real CUBIT-Det hard negatives."""

import argparse
import csv
import json
from itertools import batched
from pathlib import Path

import cv2
import numpy as np
import torch
from audit_cubit_xai import load_run
from cubit_xai_methods import cluster_stats, perturbed_patch, spatial_metrics
from explain_cubit_detections import (
    BLUR_SIGMA,
    Case,
    Frame,
    box_iou,
    clip_boxes,
    detect,
    image_tensor,
    load_frame,
    sha256,
)
from scipy.ndimage import distance_transform_edt
from ultralytics.data.augment import LetterBox
from ultralytics.utils.ops import xywh2xyxy
from validate_cubit_xai import feature_at, plt, score_states, show_panel, target_maps

# RGB visual review of localized features on the held-out frame, using content fractions.
# These describe visible artifacts and do not establish the absence of cracks elsewhere.
ARTIFACTS = {
    "hk2427.jpg": ("cast shadow from diagonal bracket", (0.58, 0.13, 0.94, 0.65)),
    "hk3025.jpg": ("straight exposed reinforcement in spall", (0.20, 0.35, 0.67, 0.65)),
    "hk3277.jpg": ("beam opening / dark construction edge", (0.26, 0.24, 0.87, 0.57)),
    "hk2214.jpg": ("vertical dark joint-like strip, ambiguity retained", (0.65, 0.21, 0.81, 0.99)),
    "hk3722.jpg": ("hanging cable below ceiling", (0.50, 0.03, 0.71, 0.86)),
    "hk3789.jpg": ("dark facade staining / runoff-like discoloration", (0.34, 0.21, 0.89, 0.62)),
    "hk3428.jpg": ("thin crossing cable-like features, ambiguity retained", (0.08, 0.06, 0.62, 0.65)),
    "hk2283.jpg": ("straight projecting bars and window edge", (0.04, 0.35, 0.48, 0.85)),
    "hk2047.jpg": ("overhang shadow and closely spaced edge lines", (0.53, 0.13, 0.98, 0.60)),
    "hk3437.jpg": ("continuous ceiling–wall intersection", (0.25, 0.48, 0.92, 0.78)),
}

PAIRED_STREAKS = {
    "hk4865.jpg": {
        "crack": (333, 509, 445, 685), "stain_like": (652, 509, 764, 685),
        "nearby": (485, 509, 597, 685),
    },
    "hk2678.jpg": {
        "crack": (572, 222, 684, 398), "annotated_moisture": (170, 222, 282, 398),
        "nearby": (691, 222, 803, 398),
    },
}


def component_count(mask, minimum=5):
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return int((stats[1:, cv2.CC_STAT_AREA] >= minimum).sum())


def thinning(mask):
    """Zhang-Suen thinning on the bounded region of the selected connected crack."""
    yy, xx = np.where(mask)
    ys = slice(yy.min(), yy.max() + 1)
    xs = slice(xx.min(), xx.max() + 1)
    current = np.pad(mask[ys, xs], 1)
    while True:
        changed = False
        for first in (True, False):
            neighbors = [np.roll(current, (a, b), axis=(0, 1)) for a,b in
                         ((1,0),(1,-1),(0,-1),(-1,-1),(-1,0),(-1,1),(0,1),(1,1))]
            degree = np.sum(neighbors, axis=0)
            changes = np.sum([~a & b for a,b in zip(neighbors,neighbors[1:]+neighbors[:1])], axis=0)
            north, _, east, _, south, _, west, _ = neighbors
            keep = ((north & east & south) | (east & south & west) if first
                    else (north & east & west) | (north & south & west))
            remove = current & (degree>=2) & (degree<=6) & (changes==1) & ~keep
            changed |= bool(remove.any())
            current &= ~remove
        if not changed:
            break
    skeleton = np.zeros_like(mask)
    skeleton[ys, xs] = current[1:-1, 1:-1]
    return skeleton


def branch_pixels(mask, skeleton):
    points = {tuple(point) for point in np.argwhere(skeleton)}
    graph = {
        (y,x): {(y+dy,x+dx) for dy in (-1,0,1) for dx in (-1,0,1)
                if (dy or dx) and (y+dy,x+dx) in points}
        for y,x in points
    }
    branch = []
    for endpoint in sorted(p for p,n in graph.items() if len(n)==1):
        path = [endpoint]
        previous, current = endpoint, next(iter(graph[endpoint]))
        while len(graph[current]) == 2:
            path.append(current)
            previous, current = current, next(iter(graph[current] - {previous}))
        if len(graph[current]) >= 3 and 15 <= len(path) <= 0.23*len(points):
            branch.append(path)
    if not branch:
        return None
    path = min(branch, key=len)
    marked = np.zeros_like(mask)
    coords = np.array(path)
    marked[coords[:,0],coords[:,1]] = True
    closest = distance_transform_edt(~skeleton, return_distances=False, return_indices=True)
    return mask & marked[tuple(closest)]


def read_crack(root, row, size):
    image_path, mask_path = root / row["image"], root / row["mask"]
    image = cv2.imread(str(image_path))
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if image is None or mask is None or mask.shape != image.shape[:2]:
        raise ValueError(f"source image/mask mismatch for {row['sample_id']}")
    full = mask > 0
    counts, features, stats, _ = cv2.connectedComponentsWithStats(full.astype(np.uint8), connectivity=8)
    if counts < 2:
        return None
    i = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    points = np.argwhere(features == i)
    cy,cx = np.median(points,axis=0).astype(int)
    width = 768
    x = int(np.clip(cx-width//2,0,mask.shape[1]-width))
    y = int(np.clip(cy-width//2,0,mask.shape[0]-width))
    crop = image[y:y+width,x:x+width]
    mask_crop = cv2.resize(full[y:y+width,x:x+width].astype(np.uint8),(size,size),
                           interpolation=cv2.INTER_NEAREST).astype(bool)
    crack_crop = cv2.resize((features[y:y+width,x:x+width]==i).astype(np.uint8),(size,size),
                            interpolation=cv2.INTER_NEAREST).astype(bool)
    yl,xl = np.where(crack_crop)
    if len(yl) < 220 or max(np.ptp(xl), np.ptp(yl)) < 60:
        return None
    box = np.array([xl.min(),yl.min(),xl.max()+1,yl.max()+1,0], dtype=float)
    standardized = LetterBox(new_shape=(size,size))(image=crop)
    frame = Frame(image_path,mask_path,standardized,(0,0,size,size),crop.shape[:2],box[None])
    return frame, crack_crop, mask_crop, [x,y,x+width,y+width]


def edit(image, region, replacement):
    result = image.copy()
    result[region] = replacement[region]
    return result


def removed(image, region):
    return cv2.inpaint(image, region.astype(np.uint8), 4, cv2.INPAINT_TELEA)


def experiments(image, crack, all_cracks, skeleton):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    distance = distance_transform_edt(~crack)
    ring = (distance<=3.5) & ~all_cracks
    clean = removed(image, crack)
    values = {"CF-01/lighten": (edit(image, crack, cv2.addWeighted(image,0.45,clean,0.55,0)),
                                crack, crack),
              "CF-01/darken": (edit(image, crack, cv2.addWeighted(image,1.55,clean,-0.55,0)),
                               crack, crack)}
    edge = ((distance<=3.5) & ~skeleton) & (~all_cracks | crack)
    values["CF-02/edge_blur"] = (edit(image,edge,cv2.GaussianBlur(image,(0,0),2)), edge, crack)
    yy,xx = np.where(crack)
    points = np.stack([yy,xx], axis=1)
    _,_,axes = np.linalg.svd(points-points.mean(0), full_matrices=False)
    projection = (points-points.mean(0)) @ axes[0]
    ordered = np.argsort(projection, kind="stable")
    middle = np.argsort(np.abs(projection), kind="stable")
    count = min(max(24, round(len(yy)*0.08)), len(yy)//4)

    def point_mask(indices):
        result = np.zeros_like(crack)
        result[yy[indices],xx[indices]] = True
        return result

    def topology_pair(prefix, target, sham, valid):
        if valid:
            for role,region in (("feature",target),("matched_tip",sham)):
                values[f"{prefix}/{role}"] = removed(image,region),region,crack & ~region

    center, tip = point_mask(middle[:count]), point_mask(ordered[:count])
    base = component_count(crack)
    topology_pair("CF-03",center,tip,
                  component_count(crack & ~center)>base>=component_count(crack & ~tip))
    if "CF-03/feature" in values:
        center_point = points[middle[:count]].mean(0)
        distance_from_center = np.linalg.norm(points-center_point, axis=1)
        protected = distance_transform_edt(~skeleton) <= 1
        eligible = np.flatnonzero(~protected[yy,xx])
        local_indices = eligible[np.argsort(distance_from_center[eligible],kind="stable")][:count]
        local = point_mask(local_indices)
        if len(local_indices) == count and component_count(crack & ~local) <= base:
            centroid_distance = np.linalg.norm(points[local_indices].mean(0)-center_point)
            if centroid_distance <= 18:
                values["CF-03/local_intact"] = removed(image,local),local,crack & ~local
    branch = branch_pixels(crack,skeleton)
    if branch is not None:
        k = int(branch.sum())
        axis_tip = ordered[~branch[yy[ordered],xx[ordered]]][:k]
        topology_pair("CF-04",branch,point_mask(axis_tip),bool(k and len(axis_tip)==k))
    closest = distance_transform_edt(~crack, return_distances=False, return_indices=True)
    ring_neighbors = np.argwhere(ring & (distance<=1))
    if len(ring_neighbors):
        k = min(len(ring_neighbors),len(yy))
        rng = np.random.default_rng(42)
        selected = ring_neighbors[rng.choice(len(ring_neighbors),k,replace=False)]
        grown = np.zeros_like(crack)
        grown[selected[:,0],selected[:,1]] = True
        values["CF-05/widen"] = (edit(image,grown,image[tuple(closest)]),grown,crack|grown)
        # Same number of pixels and source crack colors, displaced to nearby intact background.
        distant = np.argwhere((distance>=12) & (distance<=22) & ~all_cracks)
        if len(distant)>=k:
            distant = distant[rng.choice(len(distant),k,replace=False)]
            sham = np.zeros_like(crack)
            sham[distant[:,0],distant[:,1]] = True
            patch = image.copy()
            patch[sham] = image[closest[0][grown],closest[1][grown]]
            values["CF-05/displaced_pixels"] = patch,sham,crack
    nearby = (distance>4) & (distance<=9) & ~all_cracks
    far_coords = np.argwhere((distance>=20) & (distance<=35) & ~all_cracks)
    k = int(nearby.sum())
    if 0 < k <= len(far_coords):
        coords = far_coords[np.random.default_rng(42).choice(len(far_coords),k,replace=False)]
        far = np.zeros_like(crack)
        far[coords[:,0],coords[:,1]] = True
        blur = cv2.GaussianBlur(image,(0,0),3)
        values["CF-06/near_background"] = edit(image,nearby,blur),nearby,crack
        values["CF-06/far_background"] = edit(image,far,blur),far,crack
    return values,gray,edge


def proposal(model, frame, args, roi, match):
    with torch.no_grad():
        decoded, _ = model(image_tensor([frame.image],args.device))
    boxes, ids = detect(decoded)[0]
    clip_boxes(boxes,frame.content)
    indices = np.flatnonzero(boxes[:,5]==0)
    overlap = box_iou(roi,boxes[:,:4])
    if match:
        eligible = indices[overlap[indices]>=0.5]
        if not len(eligible):
            return None,boxes
        index = eligible[np.argmax(overlap[eligible])]
        return Case(frame.path,boxes[index],int(ids[index]),roi),boxes
    xyz = decoded[0,:4].T.detach().cpu().numpy()
    inside = ((xyz[:,0]>=roi[0]) & (xyz[:,0]<roi[2]) & (xyz[:,1]>=roi[1]) & (xyz[:,1]<roi[3]))
    selected = indices[inside[ids[indices]]]
    if len(selected):
        j = selected[0]
        return Case(frame.path,boxes[j],int(ids[j]),None),boxes
    raw_scores = decoded[0,4].cpu().numpy()
    eligible = np.flatnonzero(inside)
    if not len(eligible):
        return None,boxes
    anchor = int(eligible[np.argmax(raw_scores[eligible])])
    raw_box = xywh2xyxy(decoded[0,:4,anchor][None]).cpu().numpy()
    clip_boxes(raw_box,frame.content)
    return Case(frame.path,np.r_[raw_box[0],raw_scores[anchor],0],anchor,None),boxes


def crack_pilot(model, run, args):
    root = args.inseg
    with (root/"prepared/crack_v1/manifest.csv").open(newline="",encoding="utf-8") as f:
        manifest = [r for r in csv.DictReader(f) if r["split"]=="test"]
    rng = np.random.default_rng(20261210)
    rng.shuffle(manifest)
    rows, rejected, drawn = [], [], set()
    for source in manifest[:args.screen]:
        prepared = read_crack(root,source,run["settings"]["imgsz"])
        if prepared is None:
            rejected.append([source["sample_id"],"no eligible crack mask"])
            continue
        frame, mask, all_cracks, crop = prepared
        case,_ = proposal(model,frame,args,frame.labels[0,:4],match=True)
        if case is None:
            rejected.append([source["sample_id"],"no post-NMS crack matched the crop mask box"])
            continue
        skeleton = thinning(mask)
        variants,gray,edge = experiments(frame.image,mask,all_cracks,skeleton)
        source_laplacian = np.abs(cv2.Laplacian(gray,cv2.CV_64F))
        results = dict(score_states(model,frame,case,[("original",frame.image)] +
                                    [(key,v[0]) for key,v in variants.items()],args))
        pred, raw = model(image_tensor([frame.image],args.device).requires_grad_())
        maps,stride,_,_ = target_maps({"class":raw["scores"][0,0,case.anchor]},
            feature_at(raw["feats"],case.anchor),frame,case.prediction[:4])
        result = {
            "id":source["sample_id"], "image":source["image"], "source_sha256":sha256(frame.path),
            "mask_sha256":sha256(frame.label_path), "crop_xyxy":crop, "anchor":case.anchor,
            "stride":stride, "mask_area":int(mask.sum()), "skeleton_pixels":int(skeleton.sum()),
            "original":results["original"],
            "spatial":{m:spatial_metrics(c,frame.content,mask) for m,c in maps["class"].items()},
            "edits":{},
        }
        del raw,pred
        for name,(image, edited, new_mask) in variants.items():
            intensity = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            moved = np.any(image != frame.image,axis=-1)
            assert not np.any(moved & ~edited)
            result["edits"][name] = results[name] | {
                "drop_pp":100*(results["original"]["confidence"]-results[name]["confidence"]),
                "edited_budget_px":int(edited.sum()), "changed_px":int(moved.sum()),
                "original_crack_gray_mean":float(gray[mask].mean()),
                "edited_crack_gray_mean":float(intensity[mask].mean()),
                "mean_absolute_gray_edit":float(np.abs(
                    intensity[edited].astype(np.float32)-gray[edited]
                ).mean()),
                "original_edge_laplacian_mean":float(source_laplacian[edge].mean()),
                "edited_edge_laplacian_mean":float(np.abs(cv2.Laplacian(intensity,cv2.CV_64F))[edge].mean()),
                "annotated_components_before":component_count(mask),
                "annotated_components_after":component_count(new_mask),
                "annotated_area_after":int(new_mask.sum()),
                "skeleton_pixels_changed":int((skeleton & moved).sum()),
            }
        rows.append(result)
        tags = {"base"} | {name.split("/")[0] for name in variants}
        if tags-drawn:
            draw_edits(frame,case,mask,variants,result,args.output/f"crack-edits-{len(rows):02d}.png")
            drawn |= tags
        if len(rows)>=args.cases:
            break
    return rows,rejected


def draw_edits(frame,case,mask,variants,row,output):
    entries = [("Original with segmentation mask",frame.image,mask.astype(float))] + [
        (f"{key} / {row['edits'][key]['drop_pp']:+.1f} pp",v[0],None) for key,v in variants.items()]
    fig,axes = plt.subplots((len(entries)+3)//4,4,figsize=(13,10),layout="constrained",squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax,(label,image,cam) in zip(axes.ravel(),entries):
        show_panel(ax,image,frame.content,case.prediction[:4],label,cam)
    fig.suptitle(f"{frame.path.name} | real test crop | fixed crack candidate {case.anchor}")
    fig.savefig(output,dpi=145)
    plt.close(fig)


def negative_screen(model, run, args):
    folder = Path(run["dataset"])/"images/test"
    paths = []
    for path in sorted(folder.glob("*.jpg")):
        lines = (folder.parents[1]/"labels/test"/(path.stem+".txt")).read_text().splitlines()
        if lines and all(int(line.split()[0])!=0 for line in lines if line.strip()):
            paths.append(path)
    rows = []
    with torch.no_grad():
        for batch in batched(paths,args.batch):
            frames = [load_frame(path,run["settings"]["imgsz"]) for path in batch]
            output,_ = model(image_tensor([frame.image for frame in frames],args.device))
            scores = output[:,4,:].amax(dim=1).cpu().numpy()
            for j,(frame,(boxes,_)) in enumerate(zip(frames,detect(output),strict=True)):
                clip_boxes(boxes,frame.content)
                rows.append({"image":frame.path.name,"max_pre_nms_crack_confidence":float(scores[j]),
                             "crack_predictions":boxes[boxes[:,5]==0].tolist()})
    gallery = []
    reviewed = []
    for image,(name,relative) in ARTIFACTS.items():
        frame = load_frame(folder/image,run["settings"]["imgsz"])
        left,top,right,bottom = frame.content
        roi = np.rint(np.array(relative)*[right-left,bottom-top,right-left,bottom-top]+[left,top,left,top])
        case,boxes = proposal(model,frame,args,roi,match=False)
        if case is None:
            continue
        centers = (boxes[:,:2]+boxes[:,2:4])/2
        inside = np.all((centers>=roi[:2]) & (centers<roi[2:]),axis=1)
        displayed = bool(np.any(inside & (boxes[:,5]==0)))
        pred, raw = model(image_tensor([frame.image],args.device).requires_grad_())
        maps,_,_,_ = target_maps({"class":raw["scores"][0,0,case.anchor]},
                                 feature_at(raw["feats"],case.anchor),frame,case.prediction[:4])
        del pred,raw
        blurred = cv2.GaussianBlur(frame.image,(0,0),BLUR_SIGMA)
        square = tuple(int(v) for v in roi)
        states = [("original",frame.image),("blur_artifact",perturbed_patch(frame.image,blurred,square))]
        compared = dict(score_states(model,frame,case,states,args))
        reviewed.append({"image":image,"artifact_visual_label":name,"roi_xyxy":roi.tolist(),
                         "crack_detection_center_in_roi":displayed,"candidate":case.anchor,
                         "confidence_drop_pp":100*(compared["original"]["confidence"]-
                                                   compared["blur_artifact"]["confidence"]),
                         "measurements":compared})
        gallery.append((frame,case,maps["class"]["hirescam"],square,name,displayed))
    fig,axes = plt.subplots(len(gallery),2,figsize=(9,2.4*len(gallery)),layout="constrained")
    for (normal,cam_ax),(frame,case,cam,square,name,displayed) in zip(axes,gallery,strict=True):
        show_panel(normal,frame.image,frame.content,None,f"{frame.path.name}: {name}",patch=square)
        label = "Displayed crack detection" if displayed else "Highest crack candidate in ROI"
        show_panel(cam_ax,frame.image,frame.content,case.prediction[:4],label,cam)
    fig.savefig(args.output/"hard-negative-review.png",dpi=125)
    plt.close(fig)
    return rows,reviewed


def within_image(model,run,args):
    rows = []
    folder = Path(run["dataset"])/"images/test"
    fig,axes = plt.subplots(2,4,figsize=(13,6),layout="constrained")
    for axes_row,(image,patches) in zip(axes,PAIRED_STREAKS.items(),strict=True):
        frame = load_frame(folder/image,run["settings"]["imgsz"])
        crack_patch = np.asarray(patches["crack"])
        labels = frame.labels[frame.labels[:,4]==0,:4]
        roi = labels[np.argmax(box_iou(crack_patch,labels))]
        case,_ = proposal(model,frame,args,roi,match=True)
        for ax in axes_row:
            ax.axis("off")
        if case is None:
            rows.append({"image":image,"status":"no matched crack prediction"})
            continue
        show_panel(axes_row[0],frame.image,frame.content,case.prediction[:4],f"{image} / original")
        patches_and_images = [(key,perturbed_patch(frame.image,cv2.GaussianBlur(
            frame.image,(0,0),BLUR_SIGMA),p)) for key,p in patches.items()]
        scores = dict(score_states(model,frame,case,[("original",frame.image),*patches_and_images],args))
        g = cv2.cvtColor(frame.image,cv2.COLOR_BGR2GRAY)
        gray = {}
        for ax,(key,variant) in zip(axes_row[1:],patches_and_images,strict=True):
            drop = 100*(scores["original"]["confidence"]-scores[key]["confidence"])
            x1,y1,x2,y2 = patches[key]
            gray[key] = float(g[y1:y2,x1:x2].mean())
            show_panel(ax,variant,frame.content,case.prediction[:4],f"{key}: {drop:+.1f} pp",patch=patches[key])
        rows.append({"image":image,"status":"measured","patches":patches,"mean_patch_gray":gray,
                     "scores":scores,"anchor":case.anchor})
    fig.savefig(args.output/"crack-vs-real-streak.png",dpi=145)
    plt.close(fig)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--inseg",type=Path,default=Path("data/CUBIT-InSeg"))
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--batch",type=int,default=8)
    parser.add_argument("--cases",type=int,default=16)
    parser.add_argument("--screen",type=int,default=100)
    args = parser.parse_args()
    if min(args.batch,args.cases,args.screen)<1:
        parser.error("batch, cases, and screen must be positive")
    run,model = load_run(args.baseline,args.device)
    args.output.mkdir(parents=True,exist_ok=False)
    cracks,rejected = crack_pilot(model,run,args)
    print(f"Crack morphology: {len(cracks)} matched crops; {len(rejected)} rejected",flush=True)
    negatives,reviewed = negative_screen(model,run,args)
    streaks = within_image(model,run,args)
    plans = [("CF-03/feature","CF-03/matched_tip"),("CF-04/feature","CF-04/matched_tip"),
             ("CF-03/feature","CF-03/local_intact"),
             ("CF-05/widen","CF-05/displaced_pixels"),("CF-06/near_background","CF-06/far_background")]
    stats = {name:cluster_stats([(r["id"],r["edits"][name]["drop_pp"]) for r in cracks if name in r["edits"]])
             for name in sorted({name for r in cracks for name in r["edits"]})}
    for target,sham in plans:
        stats[f"{target} minus {sham}"] = cluster_stats([
            (r["id"],r["edits"][target]["drop_pp"]-r["edits"][sham]["drop_pp"])
            for r in cracks if target in r["edits"] and sham in r["edits"]])
    output = {"crack_crops":cracks,"screen_rejected":rejected,"statistics":stats,
              "annotation_negative_frames":negatives,"visually_reviewed_rois":reviewed,
              "matched_crack_and_artifact_on_same_frame":streaks,
              "checkpoint_sha256":run["checkpoint_sha256"],
              "split_list_sha256":run["split_list_sha256"],
              "settings":{"cases":args.cases,"screen":args.screen,"batch":args.batch,"seed":20261210}}
    (args.output/"morphology.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",
                                               encoding="utf-8")
    print(f"Completed morphology, negative screening and two same-frame controls in {args.output}")


if __name__ == "__main__":
    main()
