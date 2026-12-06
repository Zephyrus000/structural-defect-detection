"""Remove exact decoded-image split duplicates from the three-class ROI manifests."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from structural_defect_detection.config import ConfigLoader
from structural_defect_detection.data.manifest import (
    pixel_hash,
    read_manifest,
    safe_path,
    write_manifest,
)
from structural_defect_detection.utils import write_json

SPLIT_PRIORITY = {"train": 0, "validation": 1, "test": 2}


def fingerprint(record):
    source, row = record
    path = safe_path(Path(source.root), row["image"])
    with Image.open(path) as image:
        return pixel_hash(np.asarray(image.convert("RGB")))


def prepare(config):
    records = []
    for source in config.data.sources:
        manifest = Path(source.root) / "manifest.csv"
        if source.manifest == manifest.name:
            raise ValueError("The three-class manifest needs a separate filename")
        records.extend((source, row) for row in read_manifest(manifest))
    with ThreadPoolExecutor(max_workers=8) as pool:
        hashes = list(pool.map(fingerprint, records, buffersize=64))
    split_by_hash = {}
    for (_, row), digest in zip(records, hashes, strict=True):
        highest = split_by_hash.setdefault(digest, row["split"])
        split_by_hash[digest] = max(highest, row["split"], key=SPLIT_PRIORITY.__getitem__)

    kept = defaultdict(list)
    removed = []
    for (source, row), digest in zip(records, hashes, strict=True):
        if row["split"] == split_by_hash[digest]:
            kept[source.name].append(row)
        else:
            removed.append(
                {
                    "dataset_id": source.name,
                    "sample_id": row["sample_id"],
                    "split": row["split"],
                    "retained_split": split_by_hash[digest],
                    "decoded_image_sha256": digest,
                }
            )
    for source in config.data.sources:
        path = Path(source.root) / source.manifest
        rows = kept[source.name]
        if path.exists():
            if read_manifest(path) != rows:
                raise ValueError(f"Existing derived manifest differs after rescanning: {path}")
        else:
            staging = path.with_suffix(".tmp")
            staging.unlink(missing_ok=True)
            write_manifest(staging, rows)
            staging.replace(path)
        print(source.label_class, dict(Counter(row["split"] for row in rows)), flush=True)

    output = Path(config.output.root).parent / "hybrid_split_audit.json"
    write_json(
        output, {"samples": sum(map(len, kept.values())), "excluded_exact_duplicates": removed}
    )
    print(f"Excluded {len(removed)} exact cross-split duplicate ROIs. Audit: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/experiments/cubit_hybrid_3class_roi_512_e100.yaml"
    )
    prepare(ConfigLoader.load(parser.parse_args().config))


if __name__ == "__main__":
    main()
