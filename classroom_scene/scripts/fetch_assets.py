"""Download two revision-pinned, public SimReady packages for the classroom."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import urllib.request
import time

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = [
    ("PalatialSim/palatial-nv-asset-library", "69a87329036cec0440403351c12230970c4e67d8", "D00201", "palatial"),
    ("nvidia/simready-assets", "653d91e182011f357cf1644013cc94ddf194d349", "table_metal_stainless_a03", "nvidia"),
]


def get(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                return response.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(.5 * (attempt+1))


def download(job):
    url, destination, size = job
    if not destination.exists() or destination.stat().st_size != size:
        destination.parent.mkdir(parents=True, exist_ok=True)
        data = get(url)
        if len(data) != size:
            raise RuntimeError(f"Incorrect download length: {url}")
        destination.write_bytes(data)
    return {"url": url, "path": str(destination.relative_to(ROOT)),
            "bytes": size, "sha256": hashlib.sha256(destination.read_bytes()).hexdigest()}


def attempt_download(job):
    try:
        return download(job)
    except OSError as error:
        return {"url": job[0], "error": str(error)}


def main():
    records = []
    for repo, revision, asset, publisher in PACKAGES:
        url = f"https://huggingface.co/api/datasets/{repo}/tree/{revision}/{asset}?recursive=true&limit=1000"
        tree = json.loads(get(url))
        files = [entry for entry in tree if entry["type"] == "file" and "/.thumbs/" not in entry["path"]]
        total = sum(entry["size"] for entry in files)
        if total > 100_000_000:
            raise RuntimeError(f"Unexpected package size: {repo}/{asset}: {total}")
        jobs = [(f'https://huggingface.co/datasets/{repo}/resolve/{revision}/{entry["path"]}',
                 ROOT / "assets" / publisher / entry["path"], entry["size"]) for entry in files]
        with ThreadPoolExecutor(max_workers=4) as executor:
            downloaded = list(executor.map(attempt_download, jobs))
        failures = [item for item in downloaded if "error" in item]
        if failures:
            print(json.dumps(failures, indent=2), flush=True)
            raise RuntimeError(f"{len(failures)} downloads failed; complete files are cached for resume")
        records.append({"repo": repo, "revision": revision, "asset": asset, "license": "CC-BY-4.0",
                        "files": downloaded, "bytes": total, "excluded": "Only .thumbs previews"})
        print(f"Downloaded {asset}: {len(downloaded)} files, {total/1e6:.2f} MB", flush=True)
    path = ROOT / "assets/download_manifest.json"
    path.write_text(json.dumps({"created_utc": datetime.now(timezone.utc).isoformat(), "packages": records},
                               ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
