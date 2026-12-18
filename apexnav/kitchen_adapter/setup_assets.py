"""Download the pinned public model weights; does not run Isaac or tune test data."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import urllib.request
import time
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import HfApi
from .contracts import load_config
from .assets import model_directory
from .third_party import ensure_source


def download_model(spec):
    name, revision = spec
    info = HfApi().model_info(name, revision=revision, files_metadata=True)
    destination = model_directory(name, revision)
    destination.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for entry in info.siblings:
        if not entry.rfilename.endswith((".json", ".safetensors", ".txt", ".model", ".pth")):
            continue
        path = destination/entry.rfilename
        expected = entry.lfs.sha256 if entry.lfs else None
        if not path.exists() or path.stat().st_size != entry.size:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix+".partial")
            url = f"https://huggingface.co/{name}/resolve/{revision}/{entry.rfilename}?download=true&navigation={time.time_ns()}"
            for attempt in range(3):
                try:
                    sha = hashlib.sha256()
                    with urllib.request.urlopen(url, timeout=90) as source, temporary.open("wb") as target:
                        count = 0
                        while block := source.read(4*1024*1024):
                            target.write(block); sha.update(block); count += len(block)
                            if count % (256*1024*1024) == 0:
                                print(json.dumps({"file":entry.rfilename,"bytes":count,"expected":entry.size}),flush=True)
                    if count != entry.size or (expected and sha.hexdigest() != expected):
                        raise RuntimeError("Downloaded weight size/hash does not match the official manifest")
                    temporary.replace(path)
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(2)
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while block := stream.read(4*1024*1024): digest.update(block)
        if expected and digest.hexdigest() != expected:
            raise RuntimeError(f"Existing model checksum mismatch: {path}")
        manifest[entry.rfilename] = {"bytes":path.stat().st_size,"sha256":digest.hexdigest()}
    if not manifest:
        raise RuntimeError(f"No model assets found: {name}")
    print(json.dumps({"model":name,"revision":revision,"downloaded":True}),flush=True)
    return name, {"revision":revision,"path":str(destination),"files":manifest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    root = Path(__file__).resolve().parents[1]
    lock = {"models": {}}
    specifications = [(config["perception"]["detector"], config["perception"]["detector_revision"]),
                           (config["perception"]["itm"], config["perception"]["itm_revision"])]
    if config["geometry"].get("depth_provider","depth_anything_v2")=="depth_anything_v2":
        ensure_source("Depth-Anything-V2")
        specifications.insert(0,(config["geometry"]["depth_model"],config["geometry"]["depth_revision"]))
    else:
        subprocess.run([sys.executable,"-m","kitchen_adapter.setup_optional","--depth-pro"],check=True)
        lock["native_depth"]=json.loads((Path(__file__).parent/"weights/optional_manifest.json").read_text())["depth_pro.pt"]
    with ThreadPoolExecutor(max_workers=3) as pool:
        lock["models"].update(pool.map(download_model, specifications))
    sam = ensure_source("MobileSAM")
    weights = sam/"weights/mobile_sam.pt"
    lock["mobile_sam"] = {"git_commit": subprocess.check_output(
        ["git", "--git-dir="+str(sam/".git"), "rev-parse", "HEAD"], text=True).strip(),
        "sha256": hashlib.sha256(weights.read_bytes()).hexdigest()}
    lock["depth_anything_source"] = json.loads((root/"kitchen_adapter/third_party_lock.json").read_text())["Depth-Anything-V2"]
    (root/"kitchen_adapter/weights").mkdir(exist_ok=True)
    (root/"kitchen_adapter/weights/manifest.json").write_text(json.dumps(lock, indent=2)+"\n")


if __name__ == "__main__":
    main()
