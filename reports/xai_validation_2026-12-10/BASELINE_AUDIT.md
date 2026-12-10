# YOLO11n Grad-CAM baseline audit

The original numerical baseline reproduces exactly. **114 of 120 detections had a positive Grad-CAM map. Six had an unavailable positive explanation.** The earlier text reporting 113 and seven was an arithmetic error. The original table and raw data were correct.

## Reproduction and scope

The replay used the packaged YOLO11n checkpoint (SHA-256 `975a00953d67e514e74dda74e390339f440bba2d91f484f9eebeb2b2548ff239`), FP32 960 × 960 letterbox, confidence 0.25, class-aware NMS IoU 0.70, test list and seed 42. It rescanned the 1,105 released CUBIT-Det test images. The two runs have identical case records, patch coordinates, confidence and NMS measurements, survey counts and bootstrap outputs. The sampled set contains 79 distinct image IDs. Six first examples independently matched Ultralytics preprocessing and predictions.

| Class | Annotation match | Sampled | Positive CAM | High drop, pp | Nearby drop, pp | Paired difference, pp (95% CI) |
|---|---|---:|---:|---:|---:|---:|
| Crack | Matched | 20 | 20 | 20.21 | 20.40 | −0.19 [−13.38, 13.34] |
| Crack | Unmatched | 20 | 19 | 13.18 | 11.44 | +1.74 [−1.94, 5.54] |
| Spalling | Matched | 20 | 20 | 9.80 | 3.02 | +6.78 [−1.15, 17.94] |
| Spalling | Unmatched | 20 | 19 | 5.30 | 3.09 | +2.21 [−4.90, 10.80] |
| Moisture | Matched | 20 | 17 | 4.22 | 3.46 | +0.76 [−6.38, 7.27] |
| Moisture | Unmatched | 20 | 19 | 8.65 | 2.15 | +6.51 [−0.87, 16.60] |

All six intervals include zero. The replay gives no evidence of a reliable advantage in this fixed-size baseline. It does not test equivalence or whether the detector learned structural cues.

## Verified checks

| Check | Evidence |
|---|---|
| Target ID | Ultralytics NMS returned the raw flattened candidate index. Real-checkpoint probes confirmed the index was kept exactly once, selected the expected class, and decoded to the recorded box before and after content clipping. |
| Target scalar | The pre-sigmoid logit of the selected class and candidate reproduces both the decoded confidence and the candidate's winning class. |
| Gradients and strides | Nonzero finite gradients reached the indexed Detect input at the candidate's level. The audit records the grid and every pyramid output with nonzero gradient for each probe. Grad-CAM was independently recomputed as spatial mean gradient per channel, weighted channel sum and ReLU. |
| Isolation | A same-image, same-class A→B→A check produced identical maps for A and a distinct map for B. No model parameter accumulated gradients. Six zero maps are recorded as unavailable positive attributions. |
| Alignment and selection | Native preprocessing and inverse box scaling were verified. Bilinear interpolation expands the native grid to the input canvas. The display crops away letterbox padding and scales image, CAM and boxes together. The 96 × 96 target was independently confirmed to maximize positive CAM mass within valid image content. |
| Prediction after perturbation | Protocol A scores the original candidate even when the emitted detection changes or disappears. Protocol B finds the same-class post-NMS box with maximum IoU to the original. IoU below 0.50 is recorded as disappearance. Any same-class score below this IoU cutoff is diagnostic only. |
| Annotation match | One-to-one matching in descending confidence assigns the most-overlapping available same-class annotation at IoU ≥ 0.50. An unmatched prediction can be a duplicate, a localization error, a class disagreement or a possibly unannotated defect. |
| Controls and uncertainty | Four nearby squares use the same area and blur, avoid the high-CAM square and exclude padding. Their mean is one reference value per target box. One instance per image appears within each original class-by-match stratum. The extension resamples whole images for pooled estimates. |

The 19 audit probes include 16 class-by-match-by-stride combinations and the A→B→A repeat. The original scope does not compare attribution methods, explain all available feature layers, or balance the actual overlap of random and high patches with the box. It also evaluates a score on a fixed raw candidate, which can differ from the score of a replacement detection surviving NMS. These are interpretation limits, not defects in baseline box mapping.

[Reproduction commands](PROTOCOL.md) · [Machine-readable audit](C:/Users/Root/.codex/visualizations/2026/12/10/01a25ee7-76aa-7732-ac63-2a3bd8c65f1e/xai-baseline-audit.json) · [Replay results](C:/Users/Root/.codex/visualizations/2026/12/10/01a25ee7-76aa-7732-ac63-2a3bd8c65f1e/xai-baseline-reproduction/results.json)
