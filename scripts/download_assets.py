"""Download and verify source footage and shortlisted YOLO weights with SHA-256."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from ultralytics import YOLO

SAIGON_PAGE_URL = "https://commons.wikimedia.org/wiki/File:Saigon_traffic-oVbn3HeLDA0.webm"
SAIGON_API_URL = (
    "https://commons.wikimedia.org/w/api.php"
    "?action=query&titles=File:Saigon_traffic-oVbn3HeLDA0.webm"
    "&prop=imageinfo&iiprop=url|size|sha1|mime|extmetadata&format=json"
)


def resolve_wikimedia_info() -> dict:
    req = urllib.request.Request(
        SAIGON_API_URL,
        headers={"User-Agent": "MicroTrackVision/0.1 (research/takehome; python urllib)"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    pages = data["query"]["pages"]
    page = next(iter(pages.values()))
    info = page["imageinfo"][0]
    meta = info.get("extmetadata", {})
    return {
        "url": info["url"],
        "mime": info.get("mime", "video/webm"),
        "size": info.get("size", 0),
        "author": meta.get("Artist", {}).get("value", "Wikimedia Commons contributor"),
        "license": meta.get("LicenseShortName", {}).get("value", "CC BY-SA 4.0"),
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"Already exists: {dest} ({dest.stat().st_size} bytes)")
        return
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "MicroTrackVision/0.1 (research/takehome; python urllib)"},
    )
    print(f"Downloading {url} -> {dest} ...")
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)
    print(f"Downloaded {dest} ({dest.stat().st_size} bytes)")


def main() -> None:
    raw_dir = Path("data/raw")
    weights_dir = Path("weights")
    weights_dir.mkdir(parents=True, exist_ok=True)

    wm_info = resolve_wikimedia_info()
    video_path = raw_dir / "Saigon_traffic-oVbn3HeLDA0.webm"
    download_file(wm_info["url"], video_path)
    video_hash = sha256_file(video_path)

    models = ["yolo11n", "yolo26n", "yolo26s"]
    model_manifest = {}
    for m in models:
        wpath = weights_dir / f"{m}.pt"
        print(f"Loading/downloading {wpath} ...")
        YOLO(str(wpath))
        model_manifest[m] = {
            "path": str(wpath),
            "size_bytes": wpath.stat().st_size,
            "sha256": sha256_file(wpath),
            "source": "Ultralytics official release",
            "license": "AGPL-3.0 (Ultralytics code & weights; commercial enterprise license required for proprietary redistribution)",
        }

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "videos": [
            {
                "id": "saigon_traffic",
                "page_url": SAIGON_PAGE_URL,
                "download_url": wm_info["url"],
                "author": wm_info["author"],
                "local_path": str(video_path),
                "license": wm_info["license"],
                "sha256": video_hash,
                "size_bytes": video_path.stat().st_size,
            }
        ],
        "models": model_manifest,
    }
    Path("data").mkdir(parents=True, exist_ok=True)
    Path("data/source_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("Wrote data/source_manifest.json")


if __name__ == "__main__":
    main()
