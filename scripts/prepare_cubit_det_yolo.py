"""Validate the CUBIT-Det release and prepare its official splits for YOLO."""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import tempfile
import zlib
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from structural_defect_detection.detection.data import read_boxes

CLASSES = ("crack", "spalling", "moisture")
SPLITS = ("train", "val", "test")


def official_image_ids(dataset):
    ids = {}
    for split in (*SPLITS, "trainval"):
        samples = (dataset / f"{split}.txt").read_text(encoding="utf-8-sig").split()
        if not samples or any(not re.fullmatch(r"hk\d{4}", sample) for sample in samples):
            raise ValueError(f"Invalid official image ID list: {split}")
        if len(samples) != len(set(samples)):
            raise ValueError(f"Duplicate official image IDs in {split}")
        ids[split] = sorted(samples)
    union = {sample for split in SPLITS for sample in ids[split]}
    if len(union) != sum(len(ids[split]) for split in SPLITS):
        raise ValueError("Official train, val and test lists overlap")
    if set(ids["trainval"]) != set(ids["train"]) | set(ids["val"]):
        raise ValueError("Official trainval list differs from the union of train and val")
    return ids


def split_image_archive(stack, dataset, split):
    folder = dataset / "images"
    archives = sorted(folder.glob(f"{split}2017*.zip"))
    if not archives and split == "val":
        archives = sorted(dataset.glob("images-*.zip"))
        if len(archives) == 1:
            outer = stack.enter_context(ZipFile(archives[0]))
            inner = stack.enter_context(outer.open("images/val2017.zip"))
            return stack.enter_context(ZipFile(inner))
    if len(archives) != 1:
        raise ValueError(f"Expected one image archive for {split}, got {archives}")
    return stack.enter_context(ZipFile(archives[0]))


def atomic_write(path, contents):
    if path.exists() and path.read_bytes() == contents:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        handle.write(contents)
        temporary = Path(handle.name)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def checked_image_path(source, archive, member):
    if not source.exists():
        with archive.open(member) as archived:
            atomic_write(source, archived.read())
    contents = source.read_bytes()
    info = archive.getinfo(member)
    if len(contents) != info.file_size or zlib.crc32(contents) != info.CRC:
        raise ValueError(f"Extracted image differs from its release archive member: {source}")
    with Image.open(io.BytesIO(contents)) as image:
        if image.format not in {"JPEG", "MPO"} or image.width < 10 or image.height < 10:
            raise ValueError(f"Invalid image: {source}")
        width, height = image.size
        orientation = image.getexif().get(274, 1)
        image.verify()
    if not contents.endswith(b"\xff\xd9"):
        raise ValueError(f"Missing JPEG end marker: {source}")
    return width, height, orientation, hashlib.sha256(contents).hexdigest()


def prepare_cubit_det_yolo(dataset, audit_dir):
    official = official_image_ids(dataset)
    destination = dataset / "prepared" / "yolo11"
    destination.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "dataset": "CUBIT-Det",
        "source": "https://github.com/BenyunZhao/CUBIT",
        "class_names": dict(enumerate(CLASSES)),
        "trainval_is_train_plus_val": True,
        "splits": {},
        "dropped_annotations": [],
    }
    rows = []
    image_identities = defaultdict(list)
    with tempfile.TemporaryDirectory(dir=destination) as temporary:
        raw_label = Path(temporary) / "source.txt"
        for split in SPLITS:
            folder = f"{split}2017"
            source_images = dataset / "images" / folder
            images = destination / "images" / split
            labels = destination / "labels" / split
            for directory in (source_images, images, labels):
                directory.mkdir(parents=True, exist_ok=True)
            with ExitStack() as stack:
                image_archive = split_image_archive(stack, dataset, split)
                label_archive_path = dataset / "labels" / f"{folder}.zip"
                label_archive = stack.enter_context(ZipFile(label_archive_path))
                for archive, suffix in ((image_archive, "jpg"), (label_archive, "txt")):
                    members = [
                        member.filename for member in archive.infolist() if not member.is_dir()
                    ]
                    expected = {f"{folder}/{sample}.{suffix}" for sample in official[split]}
                    if len(members) != len(expected) or set(members) != expected:
                        raise ValueError(f"Official {split} list differs from archive ({suffix})")
                    prepared = images if suffix == "jpg" else labels
                    if {path.name for path in prepared.iterdir()} - {
                        Path(name).name for name in expected
                    }:
                        raise ValueError(f"Unexpected files in prepared {split} {suffix} directory")
                counts = Counter()
                negatives = 0
                orientations = Counter()
                for sample in official[split]:
                    source = source_images / f"{sample}.jpg"
                    image = images / source.name
                    label = labels / f"{sample}.txt"
                    width, height, orientation, digest = checked_image_path(
                        source, image_archive, f"{folder}/{source.name}"
                    )
                    orientations[orientation] += 1
                    if image.exists():
                        if not image.samefile(source) and image.read_bytes() != source.read_bytes():
                            raise ValueError(
                                f"Existing prepared image differs from source: {image}"
                            )
                    else:
                        try:
                            os.link(source, image)
                        except OSError:
                            with source.open("rb") as original:
                                atomic_write(image, original.read())
                    image_identities[digest].append((split, sample))

                    member = f"{folder}/{label.name}"
                    label_bytes = label_archive.read(member)
                    raw_label.write_bytes(label_bytes)
                    dropped = []
                    boxes = read_boxes(raw_label, len(CLASSES), dropped)
                    drop_lines = {annotation["line"] for annotation in dropped}
                    clean_label = b"".join(
                        row
                        for number, row in enumerate(label_bytes.splitlines(keepends=True), 1)
                        if number not in drop_lines
                    )
                    atomic_write(label, clean_label)
                    for annotation in dropped:
                        annotation.update(
                            split=split,
                            image_id=sample,
                            label=f"{label_archive_path.name}:{member}",
                        )
                    report["dropped_annotations"].extend(dropped)
                    per_image = Counter(CLASSES[class_id - 1] for class_id, _ in boxes)
                    counts.update(per_image)
                    negatives += not boxes
                    rows.append(
                        {
                            "split": split,
                            "image_id": sample,
                            "image": image.relative_to(destination).as_posix(),
                            "label": label.relative_to(destination).as_posix(),
                            "width": width,
                            "height": height,
                            **{name: per_image[name] for name in CLASSES},
                            "image_sha256": digest,
                            "label_sha256": hashlib.sha256(clean_label).hexdigest(),
                        }
                    )
                report["splits"][split] = {
                    "images": len(official[split]),
                    "negative_images": negatives,
                    "boxes_by_class": {name: counts[name] for name in CLASSES},
                    "exif_orientation_counts": dict(sorted(orientations.items())),
                }
                print(f"Validated and prepared {split}: {len(official[split])} images", flush=True)

    report["duplicate_jpeg_groups"] = [
        group for group in image_identities.values() if len(group) > 1
    ]
    cross_split = [
        group for group in report["duplicate_jpeg_groups"] if len({split for split, _ in group}) > 1
    ]
    report["cross_split_duplicate_jpegs"] = cross_split
    report["ready"] = not cross_split
    audit_path = audit_dir / "data_audit.json"
    atomic_write(audit_path, (json.dumps(report, indent=2) + "\n").encode())
    if cross_split:
        raise ValueError(f"Identical JPEGs occur in separate splits; see {audit_path}")

    csv_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(csv_buffer, fieldnames=tuple(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(audit_dir / "manifest.csv", csv_buffer.getvalue().encode())
    data_yaml = destination / "data.yaml"
    yaml = f"path: {json.dumps(destination.as_posix())}\n"
    yaml += "".join(f"{split}: images/{split}\n" for split in SPLITS)
    yaml += "names:\n" + "".join(f"  {class_id}: {name}\n" for class_id, name in enumerate(CLASSES))
    atomic_write(data_yaml, yaml.encode())
    print(data_yaml, flush=True)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=root / "data" / "CUBIT-Det")
    parser.add_argument(
        "--audit-dir", type=Path, default=root / "artifacts" / "data" / "cubit-det-yolo11"
    )
    args = parser.parse_args()
    prepare_cubit_det_yolo(args.dataset.resolve(), args.audit_dir.resolve())
