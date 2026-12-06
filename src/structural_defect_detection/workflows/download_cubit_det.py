"""Download the public CUBIT-Det release, resume transfers, verify and extract ZIPs."""

import argparse
import hashlib
import json
import os
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

CUBIT_DET_FOLDER_ID = "1-20JAwuyyd1-Fbpa8f8jHUwtI5B0Frx5"


def main(argv=None):
    """Download and verify the selected release into the requested root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/CUBIT-Det"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--tools", type=Path, default=Path(".cache/cubit-det-tools"))
    parser.add_argument("--folder-id", default=CUBIT_DET_FOLDER_ID)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("workers must be positive")
    if args.tools.is_dir():
        sys.path.insert(0, str(args.tools.resolve()))
    import gdown

    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    inventory = root / "download_inventory.json"
    if inventory.exists():
        record = json.loads(inventory.read_text(encoding="utf-8"))
        if record.get("folder_id", CUBIT_DET_FOLDER_ID) != args.folder_id:
            raise ValueError(f"Inventory belongs to a different release: {inventory}")
        entries = record["files"]
    else:
        files = gdown.download_folder(
            id=args.folder_id,
            output=str(root),
            skip_download=True,
            quiet=True,
            use_cookies=False,
            timeout=60,
        )
        entries = [{"id": f.id, "path": Path(f.path).as_posix()} for f in files]
        inventory.write_text(json.dumps({"folder_id": args.folder_id, "files": entries}, indent=2), encoding="utf-8")

    def transfer(entry):
        path = (root / entry["path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Download path escapes root: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        marker = path.with_suffix(path.suffix + ".verified.json")
        if marker.exists() and path.exists():
            old = json.loads(marker.read_text())
            with path.open("rb") as handle:
                intact = old["sha256"] == hashlib.file_digest(handle, "sha256").hexdigest()
            if intact:
                if path.suffix.lower() == ".zip":
                    with zipfile.ZipFile(path) as archive:
                        intact = all(
                            (path.parent / m.filename).exists() for m in archive.infolist()
                        )
                if intact:
                    print(f"Verified previously: {entry['path']}", flush=True)
                    return old
        download_path = path.with_suffix(path.suffix + ".download")
        gdown.download(
            id=entry["id"],
            output=str(download_path),
            quiet=True,
            resume=True,
            use_cookies=False,
            timeout=(30, 120),
            retries=5,
        )
        digest = hashlib.sha256()
        with download_path.open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(block)
        report = {
            "id": entry["id"],
            "path": entry["path"],
            "bytes": download_path.stat().st_size,
            "sha256": digest.hexdigest(),
        }
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(download_path) as archive:
                for member in archive.infolist():
                    destination = (path.parent / member.filename).resolve()
                    if not destination.is_relative_to(path.parent):
                        raise ValueError(f"Unsafe ZIP member: {member.filename}")
                bad = archive.testzip()
                if bad:
                    raise ValueError(f"ZIP CRC mismatch: {path} / {bad}")
                archive.extractall(path.parent)
                report["members"] = len(archive.infolist())
        os.replace(download_path, path)
        temp = marker.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        os.replace(temp, marker)
        print(f"Completed {entry['path']}: {report['bytes']:,} bytes", flush=True)
        return report

    # Labels and split lists become usable while the large image archives download.
    entries.sort(key=lambda e: (e["path"].startswith("images/"), e["path"]))
    results, errors = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(transfer, e): e for e in entries}
        for future in as_completed(pending):
            entry = pending[future]
            try:
                results.append(future.result())
            except Exception as exc:
                failure = {"id": entry["id"], "path": entry["path"], "error": str(exc)}
                errors.append(failure)
                print(f"Failed {entry['path']}: {exc}", file=sys.stderr, flush=True)
    inventory.write_text(
        json.dumps(
            {
                "status": "incomplete" if errors else "completed",
                "files": sorted(results + errors, key=lambda e: e["path"]),
            },
            indent=2,
        )
    )
    if errors:
        raise SystemExit(
            f"{len(errors)} downloads failed; completed files retained. Rerun to resume."
        )
    print(f"Downloaded and verified {len(results)} files to {root}", flush=True)


if __name__ == "__main__":
    main()
