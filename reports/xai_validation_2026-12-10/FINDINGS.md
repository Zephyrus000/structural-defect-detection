# Explainability validation for structural defect detection

The frozen YOLO11n detector was more sensitive to regions selected by **HiResCAM and Gaussian ODAM** than to regions selected by Grad-CAM under the tested blur protocols. The ordering repeated on a second cohort with no shared image IDs or exact image hashes. ODAM had the strongest insertion results. Deletion and 96-pixel patch comparisons did not show a consistent winner between ODAM and HiResCAM. Crack perturbations support sensitivity to contrast, edge detail and disruption of the annotated trace under the tested interventions. The data do not establish reliable recognition of physical cracks across stain and artifact types.

## Baseline and coverage

The baseline replay reproduced all original scores, perturbations and bootstrap results. The text previously counted 113 positive maps. The table and raw results give **114 positive CAMs and six unavailable maps**. The audit checked exact candidate IDs after NMS, class logits, differentiability, pyramid dependencies, isolation between targets, inverse letterbox and patch selection. Zero maps were retained as explanation failures. The six were drawn from stride 32. [Baseline audit](BASELINE_AUDIT.md)

| Cohort | Boxes | Distinct image IDs | Grad-CAM | HiResCAM | Gaussian ODAM |
|---|---:|---:|---:|---:|---:|
| Original exploratory cohort | 120 | 79 | 114 | 120 | 120 |
| Image-disjoint repeat | 72 | 52 | 71 | 72 | 72 |

The new cohorts include 9,309 and 5,524 single-patch measurement rows, respectively. Each row stores the fixed raw candidate logit and confidence as well as post-NMS confidence and box IoU. The repeat samples the same test release, and the available labels do not establish building/session independence.

## Faithfulness by method

The table reports paired improvement over random. Positive values favor high-attribution-first. Patch effects use confidence percentage points (pp). AUC contrasts use confidence on the 0–1 scale. Brackets indicate image-cluster bootstrap 95% intervals.

| Method | Extra 96-pixel confidence drop, original | Extra 96-pixel confidence drop, repeat | Deletion AUC gain, original / repeat | Insertion AUC gain, original / repeat |
|---|---:|---:|---:|---:|
| Grad-CAM | +1.13 [−1.70, 3.63] | +3.15 [−0.46, 7.07] | 0.062 / 0.052 | 0.051 / 0.044 |
| HiResCAM | +31.95 [26.52, 37.20] | +31.59 [25.62, 37.34] | 0.166 / 0.169 | 0.164 / 0.176 |
| Gaussian ODAM | +28.57 [22.21, 34.89] | +32.57 [25.74, 38.91] | 0.168 / 0.161 | 0.224 / 0.211 |

Direct ODAM–HiResCAM insertion differences for fixed-candidate confidence were +0.059 [0.040, 0.081] and +0.035 [0.009, 0.063]. The respective deletion differences were +0.002 [−0.001, 0.006] and −0.008 [−0.027, 0.001]. Post-NMS preservation gave insertion differences of +0.070 [0.049, 0.092] and +0.040 [0.011, 0.070]. Its deletion contrast was uncertain in the original cohort and favored ODAM in the repeat. ODAM is the preferred map for this insertion setting. HiResCAM is a useful unsmoothed reference and gave higher box-energy agreement here.

At 96 pixels, blurring the high-attribution patch led to disappearance (same-class match IoU < 0.50) in 80.0% of HiResCAM boxes and 79.2% of ODAM boxes in the original cohort. Their four nearby controls averaged 26.5% and 26.0%. Grad-CAM was 9.6% versus 8.8%. Fixed-candidate scores and preserved detections answer separate questions.

Box coverage remains a confounder in the unrestricted local comparison. At 96 pixels, an average of 79% of HiResCAM high-patch area overlapped the predicted box, versus 59% of nearby-control area. After retaining only controls within 0.15 absolute overlap of the high patch, the original high-versus-nearby advantages were +25.79 pp for HiResCAM (72 boxes), +18.55 pp for ODAM (71) and +0.83 pp for Grad-CAM (113). The repeat yielded +27.64, +26.70 and +1.95 pp, respectively. Both spatial-gradient intervals still excluded zero. The Grad-CAM intervals still included zero.

On all eligible original 96-pixel comparisons to *low attribution inside the box*, Grad-CAM high patches decreased confidence **19.72 pp less** than the low patches (64 cases). HiResCAM and ODAM high patches decreased it 25.08 and 23.51 pp more (52 and 53 cases). The overlap-restricted Grad-CAM contrast reversed, +15.99 pp on 20 cases and +16.28 pp on 10 repeat cases. The subset is smaller and conditions on comparable geometry. Grad-CAM also beat nearby random in pooled progressive deletion and at 192 pixels, particularly for spalling. Its outcome depends on scale and control definition.

D-RISE used 192 masks per instance on six targets from four images. Confidence deletion improved over random by 0.289 [0.174, 0.422], while the insertion gain was 0.007 [−0.022, 0.022]. This is a small reference run with a different generation target and masker. It does not settle the method ranking. [D-RISE](https://arxiv.org/abs/2006.03204)

## Defect class, patch scale and feature stride

Extra confidence drop relative to nearby random controls in the original cohort, in pp. These comparisons use the same perturbation area within each scale. Larger patches remove more context and may alter several cues.

| Class and method | 48 px | 96 px | 192 px | Adaptive |
|---|---:|---:|---:|---:|
| Crack, Grad-CAM | 3.07 | 0.49 | 0.27 | −2.51 |
| Crack, HiResCAM | 18.32 | 29.86 | 35.58 | 21.33 |
| Crack, ODAM | 15.28 | 22.16 | 34.56 | 16.79 |
| Spalling, Grad-CAM | −0.26 | 1.87 | 12.71 | 3.24 |
| Spalling, HiResCAM | 14.23 | 35.25 | 50.52 | 33.69 |
| Spalling, ODAM | 13.67 | 35.04 | 49.10 | 22.57 |
| Moisture, Grad-CAM | 2.92 | 1.01 | 6.39 | 3.63 |
| Moisture, HiResCAM | 20.41 | 30.75 | 44.62 | 25.62 |
| Moisture, ODAM | 16.47 | 28.52 | 48.39 | 22.39 |

The original detection-stride strata contain 10 P3, 38 P4 and 72 P5 detections. HiResCAM deletion gains were 0.084, 0.114 and 0.205. ODAM gains were 0.084, 0.114 and 0.208. These groups have different predictions and box sizes.

In the paired pyramid pilot, 30 candidates retained their detection index and class. Gradients reached P3 for P3 detections, P3/P4 for P4 detections, and P3/P4/P5 for P5 detections in this graph. Among the 12 P5 targets, ODAM's 96-pixel extra drop was 13.91 pp from P3, 24.56 from P4 and 20.96 from native P5. Paired differences to P5 included zero. On the 12 P4 targets, ODAM from P3 was 4.18 pp weaker than native P4 [−9.01, −0.50]. Finer upstream activation grids did not consistently improve this criterion. Separate ODAM maps for all four regression boundaries were available for all 120 exploratory detections.

## Spatial and instance specificity

| Diagnostic | Grad-CAM | HiResCAM | Gaussian ODAM |
|---|---:|---:|---:|
| Mean energy in matched CUBIT-Det annotation box | 24.0% | 93.4% | 90.3% |
| Pointing-game hits, matched box | 19/57 | 60/60 | 59/60 |
| Mean energy divided by annotation area fraction | 3.48× | 33.91× | 31.83× |
| Mean energy in aligned crack masks, InSeg crop pilot | 5.7% | 13.6% | 10.4% |
| Pointing-game hits, crack masks | 1/24 | 3/24 | 3/24 |

In 25 available same-image pairs of spatially distinct, same-class matched boxes, the mean energy preference for each map's own annotation over the other annotation was 0.018 [−0.021, 0.068] for Grad-CAM, 0.892 [0.849, 0.935] for HiResCAM and 0.838 [0.789, 0.887] for ODAM. This supports instance discrimination for the spatial-gradient maps in those pairs. The detection head's local spatial dependency can contribute to the effect. The pixel-mask result also shows how much less specific the maps are at the actual crack trace than at box scale.

Among the 60 annotation-unmatched sampled boxes, 30 had no close relevant annotation, 19 had a low-overlap same-class annotation consistent with localization error, eight were duplicate matches and three overlapped an annotation of another class at IoU ≥ 0.50. The 30 background-or-unannotated cases can include missing annotations. The image of `hk3918.jpg` provides a concrete low-overlap crack example in which the visible crack continues outside the selected box.

## Morphological perturbations and hard negatives

The pilot retained 24 matched CUBIT-InSeg real test crops after screening 43. Eighteen candidate crops did not yield a qualifying post-NMS crack box. One lacked an eligible mask. The following effects use the fixed crack candidate. Intervals are 95% image-bootstrap intervals.

| Intervention or paired contrast | n | Extra or absolute confidence drop, pp |
|---|---:|---:|
| CF-01 lightening on the annotated trace | 24 | +19.19 [10.84, 28.33] |
| CF-01 darkening on the annotated trace | 24 | +3.11 [−0.96, 7.71] |
| CF-02 softening edges with skeleton pixels held fixed | 24 | +8.39 [3.40, 13.79] |
| CF-03 center interruption minus equal-area tip removal | 23 | +22.43 [11.63, 33.80] |
| CF-03 center interruption minus equal-area nearby edit preserving connection | 20 | +21.23 [10.74, 32.16] |
| CF-04 branch removal minus equal-area tip removal | 19 | −2.02 [−5.59, 0.24] |
| CF-05 widening | 24 | +0.26 [−0.25, 0.80] |
| CF-06 nearby background smoothing minus further background smoothing | 24 | +0.25 [−2.27, 3.29] |

The 20 local controls preserved the skeleton and annotated connectivity at equal edit area. Removing the central section changed more luminance per selected pixel (17.38 grayscale levels versus 8.51). The result supports sensitivity to disrupting the visible trace under the intervention and leaves a contrast-removal confounder. CF-02 changed zero skeleton pixels and reduced the measured edge Laplacian. CF-04 was inconclusive. CF-05's same-area displaced-pixel edit created a speckled artifact and reduced confidence 28.61 pp on average. Treat it as a stress test. It cannot isolate width sensitivity. Orientation and elongation were not independently isolated.

For two real frames containing an annotated crack and a neighboring dark region, blur on the crack reduced its fixed score by 83.79 and 71.32 pp. Equal-area blur on the stain-like streak or annotated moisture increased those scores slightly (0.41 and 0.14 pp). Nearby surface blur reduced scores by 35.60 and 7.03 pp. The comparison regions differ in darkness and morphology, and one streak is visually classified only. These are two examples of local distinction, with no general estimate for crack-like stains.

In 81 test frames with other defect annotations and zero crack labels, 14 contained at least one predicted crack and 16 crack boxes were emitted (17.28% of frames and 0.198 boxes per frame). The median maximum raw crack confidence was 0.041, with quartiles 0.007 and 0.125. This is an annotation-negative alarm rate. Unlabeled cracks cannot be ruled out at image level. Of ten separately reviewed artifact ROIs, one contained the center of a crack detection and was marked ambiguous for possible thin cable-like features. The review covered stain/runoff-like discoloration, cast shadow, joints or construction edges, cables and exposed reinforcement. It did not yield a verified scratch group.

## Interpretation for the report

- **Supported within this study.** The implementation targets exact retained candidates. HiResCAM and Gaussian ODAM provide more predictive rankings under tested blur interventions than Grad-CAM, including on the image-disjoint repeat. Their maps distinguish several same-class instances. The morphology pilot found sensitivity to lightening, edge softening and removing a connected section of the annotated crack.
- **Conditional.** ODAM leads for insertion with blur. The method ranking depends on the metric. Attribution concentrated inside a box and sensitivity to masking can follow the head's receptive field. The crack-versus-stain comparison is limited to two same-frame candidates with unequal appearance.
- **Open.** The study does not isolate all morphology concepts, measure physical fracture characteristics, establish a natural width effect, or validate scratch recognition. A larger set with independently verified artifact regions, physical-site separation and photometrically matched interventions is needed for broader claims.

One initial six-box smoke run failed to deserialize box coordinates into the spatial-metric routine. Converting the input to an array fixed the error before the full runs. The experiment restricted inference and gradient extraction to offline scripts. No checkpoint, architecture, split or source report was changed.

[Protocol and reproduction](PROTOCOL.md) · [Exploratory statistics](C:/Users/Root/.codex/visualizations/2026/12/10/01a25ee7-76aa-7732-ac63-2a3bd8c65f1e/xai-validation/statistics.json) · [Repeat statistics](C:/Users/Root/.codex/visualizations/2026/12/10/01a25ee7-76aa-7732-ac63-2a3bd8c65f1e/xai-confirmation/statistics.json) · [Same-cohort curves](C:/Users/Root/.codex/visualizations/2026/12/10/01a25ee7-76aa-7732-ac63-2a3bd8c65f1e/xai-comparison-summary/common-cohort-curves.png) · [Morphology data](C:/Users/Root/.codex/visualizations/2026/12/10/01a25ee7-76aa-7732-ac63-2a3bd8c65f1e/xai-morphology-local-control/morphology.json)
