"""Count class IDs in a directory of YOLO annotation files."""

import argparse
from collections import Counter
from pathlib import Path


def count_labels(directory: Path) -> Counter[int]:
    """Count every non-blank annotation by its first, class-ID field."""
    counts = Counter()
    for path in directory.rglob("*.txt"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if fields := line.split():
                counts[int(fields[0])] += 1
    return counts


def main(argv=None) -> None:
    """Print per-class counts and fractions for the directory supplied on the CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path("data/CUBIT-InSeg/train/labels"))
    counts = count_labels(parser.parse_args(argv).directory)
    total = counts.total()
    for class_id, count in sorted(counts.items()):
        print(f"Class {class_id}: {count} ({count / total:.1%})")


if __name__ == "__main__":
    main()
