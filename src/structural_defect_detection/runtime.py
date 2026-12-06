"""Coordinate exclusive CUDA jobs within one workspace."""

from contextlib import nullcontext
from pathlib import Path

from filelock import FileLock


def device_lock(device: str | int, directory: Path = Path(".cache/device-locks")):
    """Return a nonblocking lock for a CUDA device, or a no-op context for CPU."""
    name = str(device)
    index = "0" if name == "cuda" else name.removeprefix("cuda:")
    if not index.isdecimal():
        return nullcontext()
    directory.mkdir(parents=True, exist_ok=True)
    return FileLock(directory / f"cuda-{int(index)}.lock", timeout=0)
