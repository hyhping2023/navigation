"""Download the user-selected ModelScope mirror with pinned SHA-256 verification."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import time
import requests

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "rgbnav/weights/sam3.1"
REVISION = "616acbee0b9ed4177f1f389e3c13594a0a1f6398"
API = "https://modelscope.cn/api/v1/models/facebook/sam3.1/repo"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def download(item):
    target = DEST / item["Path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and digest(target) == item["Sha256"]:
        return item
    temporary = target.with_suffix(target.suffix + ".partial")
    for attempt in range(4):
        try:
            offset = temporary.stat().st_size if temporary.exists() else 0
            response = requests.get(API, params={"Revision": REVISION, "FilePath": item["Path"]},
                                    headers={"Range": f"bytes={offset}-"} if offset else {},
                                    stream=True, timeout=(30, 120))
            response.raise_for_status()
            mode = "ab" if offset and response.status_code == 206 else "wb"
            with temporary.open(mode) as stream:
                for block in response.iter_content(8 * 1024**2):
                    stream.write(block)
            if temporary.stat().st_size != item["Size"] or digest(temporary) != item["Sha256"]:
                temporary.unlink(missing_ok=True)
                raise ValueError("Size/hash mismatch: " + item["Path"])
            temporary.replace(target)
            print(json.dumps({"downloaded": item["Path"], "bytes": item["Size"]}), flush=True)
            return item
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    response = requests.get(API + "/files", params={"Revision": REVISION, "Recursive": "true"}, timeout=60)
    response.raise_for_status()
    data = response.json()
    if not data.get("Success"):
        raise RuntimeError(data)
    items = [x for x in data["Data"]["Files"] if x["Type"] == "blob" and x["Path"] != ".gitattributes"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        files = list(pool.map(download, items))
    (DEST / "download_receipt.json").write_text(json.dumps({
        "model_id": "facebook/sam3.1", "provider": "ModelScope", "revision": REVISION,
        "all_sha256_verified": True, "files": files}, indent=2) + "\n")
