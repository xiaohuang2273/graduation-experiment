from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

CLOUDSEN12_V1_REPO = "csaybar/CloudSEN12-high"
CLOUDSEN12_V1_REVISION = "d97728dd61858a21c7d6bc61385687d328433cba"
SPLITS = ("train", "val", "test")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_cloudsen12_v1_metadata(destination: Path) -> dict[str, object]:
    """Download only the small official metadata files, never the full ~1 TB dataset."""
    destination.mkdir(parents=True, exist_ok=True)
    files: list[dict[str, object]] = []
    for split in SPLITS:
        output = destination / f"{split}.csv"
        url = (
            f"https://huggingface.co/datasets/{CLOUDSEN12_V1_REPO}/resolve/"
            f"{CLOUDSEN12_V1_REVISION}/{split}/metadata.csv?download=true"
        )
        if not output.exists():
            with urllib.request.urlopen(url, timeout=120) as response, output.open("wb") as handle:
                while chunk := response.read(1024 * 1024):
                    handle.write(chunk)
        files.append(
            {
                "split": split,
                "path": str(output),
                "bytes": output.stat().st_size,
                "sha256": _sha256(output),
            }
        )
    manifest: dict[str, object] = {
        "dataset": CLOUDSEN12_V1_REPO,
        "revision": CLOUDSEN12_V1_REVISION,
        "files": files,
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest

