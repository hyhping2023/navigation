"""Fetch official optional DROID/Depth Pro weights and record their checksums."""

from pathlib import Path
import argparse
import hashlib
import json
import shutil
import urllib.request
from .third_party import ensure_source


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth-pro",action="store_true")
    parser.add_argument("--droid",action="store_true")
    args=parser.parse_args()
    root=Path(__file__).parent/"weights";root.mkdir(exist_ok=True)
    specs=[]
    if args.depth_pro:
        ensure_source("ml-depth-pro")
        specs.append(("depth_pro.pt","https://ml-site.cdn-apple.com/models/depth-pro/depth_pro.pt"))
    if args.droid:
        ensure_source("DROID-SLAM",recursive=True)
        specs.append(("droid.pth","https://drive.usercontent.google.com/download?id=1PpqVt1H4maBa_GbPJp4NwxRsd9jk-elh&export=download&confirm=t"))
    path=root/"optional_manifest.json"
    manifest=json.loads(path.read_text()) if path.exists() else {}
    for name,url in specs:
        target=root/name
        if not target.exists():
            temporary=target.with_suffix(".partial")
            with urllib.request.urlopen(url,timeout=90) as source,temporary.open("wb") as destination:
                shutil.copyfileobj(source,destination)
            temporary.replace(target)
        digest=hashlib.sha256()
        with target.open("rb") as stream:
            while block:=stream.read(4*1024*1024): digest.update(block)
        sha=digest.hexdigest()
        if name in manifest and manifest[name]["sha256"]!=sha: raise RuntimeError("Optional checkpoint changed")
        manifest[name]={"url":url,"bytes":target.stat().st_size,"sha256":sha}
    path.write_text(json.dumps(manifest,indent=2)+"\n")


if __name__=="__main__": main()
