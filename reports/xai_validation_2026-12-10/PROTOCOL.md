# XAI validation protocol

## Model and cohorts

Use the existing packaged FP32 YOLO11n checkpoint, the released CUBIT-Det splits and 960 × 960 square letterboxing. Keep the standard one-to-many detection head, class-aware NMS IoU 0.70, confidence threshold 0.25 and maximum 300 detections per image. Use IEEE FP32 convolutions on CUDA. No weights or annotations are written by the experiment.

The exploratory cohort reuses all 120 original selections. It has 20 boxes in each class-by-annotation-match stratum, at most one per source image within a stratum. The repeat uses seed 2026 and samples 12 per stratum after excluding every original cohort image ID. Both cohorts are drawn from CUBIT-Det test. Structure/session identities are unavailable, so this is an image-disjoint replication within the same release.

## Attributions

The target is the pre-sigmoid class logit at the pre-NMS index returned for the retained prediction. Use the Detect input tensor for that candidate's own level, P3 (120 × 120, stride 8), P4 (60 × 60, stride 16) or P5 (30 × 30, stride 32). These are different detection cohorts. No candidate is reassigned to a different level. Other pyramid outputs may be upstream through the neck. The direct-head comparison controls the layer by using the same feature tensor for all gradient methods.

- **Grad-CAM** spatially averages gradients per channel before weighting activations and applying ReLU. [Selvaraju et al.](https://arxiv.org/abs/1610.02391)
- **HiResCAM** sums the elementwise activation–gradient product over channels and keeps the positive part for this comparison. Its published faithfulness proof has architecture conditions, so the YOLO11n comparison is empirical. [Draelos and Carin](https://arxiv.org/abs/2011.08891)
- **ODAM Gaussian** follows the paper's local-gradient smoothing before the same spatial product. This experiment chooses a Gaussian standard deviation of the shorter predicted side divided by six feature strides, clipped to 0.6–2.0 feature cells. The authors' public visualization script also contains an unsmoothed variant. At the same target and feature tensor, unsmoothed ODAM and positive HiResCAM are identical. Separate ODAM maps for decoded left, top, right and bottom coordinates use the box-regression branch. Positive values show support for increasing the selected coordinate. [Zhao and Chan, §3.1](https://openreview.net/forum?id=kJWcI39kXY) · [Authors' visualization script](https://github.com/Cyang-Zhao/ODAM/blob/main/tools/savefig_odam.py)
- **D-RISE** is a pilot on the first target in each class-by-match stratum. Generate 192 random Bernoulli masks per target on a 16 × 16 grid, bilinearly upsample with random spatial offsets. Score the best surviving proposal by class-vector cosine times box IoU. YOLO11n has no separate objectness output. Independent Gaussian blur, with separate masks derived from the resulting ranking, evaluates this reference. [Petsiuk et al.](https://arxiv.org/abs/2006.03204)

Interpolate the positive grid bilinearly, set letterbox padding to zero, and divide by the maximum over the valid image. A zero-positive map is unavailable. Coverage includes counts and positive area fraction. For matched CUBIT-Det boxes, spatial metrics use annotation boxes. The separate aligned CUBIT-InSeg crop pilot uses source masks. Energy ratio is attribution inside the annotation divided by total attribution. Area-normalized energy divides by annotation area fraction. Pointing-game success requires the maximum pixel to fall inside the annotation. These metrics show localization agreement.

The pyramid pilot repeats the 96-pixel confidence perturbation on up to two original detections per class-by-match-by-detection-stride group. Hold class, candidate and decoded box fixed. Attribute only tensors with nonzero target gradients. Compare each upstream tensor to the native tensor on the same cases.

## Perturbations and statistics

For 48, 96, and 192 pixel squares and an adaptive square (half the square root of target-box area, rounded and clipped to 32–256 pixels), find the maximum integrated attribution anywhere inside valid content. Use Gaussian blur with sigma 16 input pixels and paste the blurred pixels only in the chosen region. The controls use the same side length and operator.

1. Sample up to four nearby disjoint controls with centers within twice the side length. Prefer candidates whose fraction of area inside the predicted box is within 0.15 of the high patch. When insufficient, randomly choose from the nearest-overlap candidates under the same distance constraint.
2. Select the lowest-attribution square fully inside the predicted box and disjoint from the target patch, when possible.
3. Select a disjoint square outside the predicted box, nearby when possible and otherwise the nearest eligible square. This region can contain other visible objects. Record the actual box overlap. An unavailable control has no paired observation.

Protocol A records original and perturbed fixed-candidate logit, confidence, and drop. Protocol B matches the same-class post-NMS detection with greatest IoU relative to the original box. The preservation score is confidence × IoU for IoU ≥ 0.50 and zero otherwise. In the JSON, `post_nms.confidence` and `iou` describe the best same-class candidate and count as matched only when `survives` is true. A high-box perturbation can reduce the original raw score while a nearby anchor still emits the same defect. Initial ground-truth agreement is one-to-one greedy at IoU ≥ 0.50, ordered by detection confidence.

For progressive deletion and insertion, rank valid pixels high-first, low-first or in a shared seeded random order. Ties are shuffled with the same random permutation. Use identical Gaussian-blur replacement and budgets at 0%, 10%, 25%, 50%, 75%, 90% and 100%. Insertion reverses the complementary deletion schedule. Each case stores score curves and trapezoidal AUC for fixed-candidate confidence and detection preservation. Greater improvement means random minus high AUC for deletion and high minus random AUC for insertion. The figures show the mean on the available cases per method. The raw paired contrasts restrict method comparisons to common detections.

First average the controls within each detection. Summarize per-detection differences with mean, median, sample standard deviation, quartiles, IQR and positive fraction. Use 10,000 percentile bootstrap replicates, resampling whole image IDs to preserve within-image dependence. Pointwise 95% intervals are descriptive over multiple contrasts. No building-level bootstrap is justified by the available identifiers.

The overlap sensitivity analysis recomputes the 96-pixel comparisons using only control patches within 0.15 of the high patch's target-box coverage on each case. It includes fewer cases where control geometry cannot meet that condition. Common-cohort curves use only detections with all three gradient explanations available.

## Morphology and difficult cases

Use the seed-20261210 order from the existing CUBIT-InSeg crack test manifest. Take a 768 × 768 source crop around the largest connected annotated crack and score its 960 × 960 representation. Accept the first 24 eligible crops with a retained crack prediction at IoU ≥ 0.50 to the selected component's bounding box. Record all selection failures. This is a crop-based, correctly detected subgroup. Its transfer from CUBIT-Det and any shared structures across releases remain unverified.

Operations keep original pixels outside an explicit edit mask. Inspect real-image before/after panels and quantify changed area, affected skeleton pixels, mean grayscale, edge Laplacian and component count. Classical interpolation, blur and Telea filling act on real pixels. CF-05's displaced-pixel sham is a synthetic stress test and is unsuitable as a natural crack-width control. Two same-frame equal-area comparisons reuse manually reviewed crack, streak-like and nearby regions. Darkness, orientation and texture can still differ across those regions.

The additional CF-03 local control removes the same number of annotated foreground pixels with the same filling operator near the center cut. Keep skeleton pixels and their one-pixel neighborhood intact. Accept the local control only if the retained annotation stays connected and the two edit centroids are within 18 input pixels. Record absolute grayscale changes because matching area and position leaves differences in contrast-removal strength.

Screen all CUBIT-Det test frames that have annotations and no crack annotation. Separately review localized shadow, exposed reinforcement, opening/edge, staining/runoff-like and cable/joint-like regions on ten real images. Regions with uncertain identity are recorded as ambiguous. Annotation-negative image rates are conditional on label coverage. Scratches are unverified in this material.

## Reproduction

Run in PowerShell from the repository root with the existing research environment and local CUBIT data. Set `$origin` to the original 120-case baseline JSON and choose a new writable output directory.

```powershell
$py = '.venv/Scripts/python.exe'
$xai = 'reports/xai-run'
New-Item -Type Directory -Force -Path $xai
& $py scripts/explain_cubit_detections.py --output "$xai/baseline"
& $py scripts/audit_cubit_xai.py $origin "$xai/baseline/results.json" "$xai/baseline-audit.json"
& $py scripts/validate_cubit_xai.py $origin "$xai/comparison-pilot" --per-stratum 1 --drise-masks 24
& $py scripts/validate_cubit_xai.py $origin "$xai/comparison" --drise-masks 192
& $py scripts/cubit_xai_confirmation.py $origin "$xai/confirmation-cohort.json"
& $py scripts/validate_cubit_xai.py "$xai/confirmation-cohort.json" "$xai/confirmation"
& $py scripts/cubit_xai_pyramid.py $origin "$xai/pyramid"
& $py scripts/cubit_xai_morphology.py $origin "$xai/morphology-pilot" --cases 2 --screen 20
& $py scripts/cubit_xai_morphology.py $origin "$xai/morphology" --cases 24
& $py scripts/summarize_cubit_xai.py "$xai/comparison" "$xai/confirmation" "$xai/morphology/morphology.json" "$xai/summary"
```

The comparison produces `cases.jsonl`, `statistics.json`, `config.json` and original/test-image panels. The morphology run produces `morphology.json` and counterfactual panels. Run the audit before measuring new methods. A pilot that fails any target, numerical or alignment check must be investigated before a full run.

[Original cohort and immutable checkpoint fingerprint](C:/Users/Root/.codex/visualizations/2026/12/10/01a25ee7-76aa-7732-ac63-2a3bd8c65f1e/cubit-box-xai/results.json) · [Baseline audit](BASELINE_AUDIT.md)
