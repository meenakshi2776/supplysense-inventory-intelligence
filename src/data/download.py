"""Download the two public source files and verify them against known checksums."""

import hashlib
import os
import urllib.request
from pathlib import Path

from src.settings import RAW, load_config


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(name: str) -> Path:
    """Return the local path of a source file, downloading it if needed."""
    source = load_config()["sources"][name]
    target = RAW / source["filename"]
    if not target.exists():
        # Mirrors move; the URL can be overridden while the checksum still guards the content.
        url = os.environ.get(f"SUPPLYSENSE_{name.upper()}_URL") or source["url"]
        RAW.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(".part")
        urllib.request.urlretrieve(url, partial)
        partial.replace(target)
    if sha256(target) != source["sha256"]:
        raise ValueError(f"{target.name} does not match the expected checksum. Delete it and download again.")
    return target
