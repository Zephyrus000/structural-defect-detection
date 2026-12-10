"""Compare the two disjoint cohorts and check sensitivity to box overlap."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from cubit_xai_methods import cluster_stats
from validate_cubit_xai import METHODS, plt


def read_cohort(path):
    with (path / "cases.jsonl").open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source]
    return rows, json.loads((path / "config.json").read_text(encoding="utf-8"))


def method_contrasts(rows):
    comparisons = {}
    for metric in ("confidence", "preservation"):
        for mode, sign in (("deletion", -1), ("insertion", 1)):
            paired = []
            for row in rows:
                auc = row["curve_auc"]
                if "odam" in auc and "hirescam" in auc:
                    od, hi = (auc[m][metric][f"{mode}_high"] for m in ("odam", "hirescam"))
                    paired.append((row["image"], sign * (od - hi)))
            comparisons[f"{metric}/{mode}/odam_minus_hirescam"] = cluster_stats(paired)
    return comparisons


def overlap_sensitivity(rows):
    results = {}
    for method in METHODS:
        for role in ("random_nearby", "low"):
            observations = []
            for row in rows:
                patches = [
                    patch for patch in row["patches"]
                    if patch["method"] == method and patch["scale"] == "96"
                ]
                high = next((patch for patch in patches if patch["role"] == "high"), None)
                if high is None:
                    continue
                controls = [
                    patch["drop_pp"] for patch in patches
                    if patch["role"] == role and abs(
                        patch["patch_in_target_box_fraction"] - high["patch_in_target_box_fraction"]
                    ) <= 0.15
                ]
                if controls:
                    observations.append((row["image"], high["drop_pp"] - float(np.mean(controls))))
            results[f"{method}/{role}"] = cluster_stats(observations)
    return results


def plot_common_curves(cohorts, output):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, layout="constrained")
    for i, (name, (rows, config)) in enumerate(cohorts.items()):
        common = [row for row in rows if all(m in row["curve_auc"] for m in METHODS)]
        for j, mode in enumerate(("deletion", "insertion")):
            axis = axes[i, j]
            for method in (*METHODS, "random"):
                key = "random" if method == "random" else f"{method}/{'high' if j == 0 else 'low'}"
                points = np.array([[p["confidence"] for p in row["curves"][key]] for row in common])
                if j:
                    points = points[:, ::-1]
                axis.plot(config["fractions"], points.mean(0), label=method,
                          linestyle="--" if method == "random" else "-")
            axis.set(
                title=f"{name.replace('_', ' ')} | {mode} ({len(common)} boxes)",
                xlabel="Fraction of valid image pixels", ylabel="Fixed-candidate confidence",
                ylim=(0, 1),
            )
            axis.grid(alpha=0.22)
    axes[0, 0].legend(frameon=False)
    fig.savefig(output, dpi=155)
    plt.close(fig)


def negative_plot(morphology, output):
    values = np.array([r["max_pre_nms_crack_confidence"]
                       for r in morphology["annotation_negative_frames"]])
    fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
    ax.hist(values, bins=np.linspace(0, 1, 21), color="#276f9e")
    ax.axvline(0.25, color="#923d71", linestyle="--", label="Detector threshold 0.25")
    ax.set(
        xlabel="Maximum raw crack confidence per frame", ylabel="Frames",
        title=f"CUBIT-Det test frames without crack annotations (n={len(values)})",
    )
    ax.legend(frameon=False)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("confirmation", type=Path)
    parser.add_argument("morphology", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cohorts = {
        "original": read_cohort(args.original),
        "image_disjoint_repeat": read_cohort(args.confirmation),
    }
    first, second = (rows for rows, _ in cohorts.values())
    if {r["image_sha256"] for r in first} & {r["image_sha256"] for r in second}:
        raise ValueError("the original and confirmation cohorts share image files")
    args.output.mkdir(parents=True, exist_ok=False)
    comparisons = {
        name: {
            "box_count": len(rows),
            "image_count": len({r["image"] for r in rows}),
            "direct_method_comparison": method_contrasts(rows),
            "overlap_matched_96px": overlap_sensitivity(rows),
        }
        for name, (rows, _) in cohorts.items()
    }
    (args.output / "comparisons.json").write_text(
        json.dumps(comparisons, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    with (args.output / "overlap-matched-96px.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["cohort", "contrast", "n_boxes", "n_images", "mean_pp", "ci_low", "ci_high"])
        for name, cohort in comparisons.items():
            for key, stat in cohort["overlap_matched_96px"].items():
                writer.writerow([name, key, stat["n"], stat["n_images"], stat.get("mean"),
                                 *(stat.get("ci95") or [None, None])])
    plot_common_curves(cohorts, args.output / "common-cohort-curves.png")
    morphology = json.loads(args.morphology.read_text(encoding="utf-8"))
    negative_plot(morphology, args.output / "negative-confidence.png")
    print(f"Wrote same-case curves and overlap sensitivity to {args.output}")


if __name__ == "__main__":
    main()
