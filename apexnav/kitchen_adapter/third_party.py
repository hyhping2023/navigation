"""Checkout pinned public sources before moving them onto the shared filesystem."""

from pathlib import Path
import json
import shutil
import subprocess
import tempfile


def ensure_source(name,recursive=False):
    root=Path(__file__).resolve().parents[1]
    target=root/"third_party"/name
    if target.exists(): return target
    spec=json.loads((Path(__file__).parent/"third_party_lock.json").read_text())[name]
    target.parent.mkdir(exist_ok=True)
    # NFS maps the owner to nobody. Initialize recursive Git operations on a
    # local user-owned checkout, then move the completed sources into place.
    with tempfile.TemporaryDirectory(prefix="apexnav_source_") as temporary:
        checkout=Path(temporary)/name
        subprocess.run(["git","clone","--no-checkout",spec["url"],str(checkout)],check=True)
        subprocess.run(["git","-C",str(checkout),"checkout",spec["commit"]],check=True)
        if recursive:
            subprocess.run(["git","-C",str(checkout),"submodule","update","--init","--recursive"],check=True)
        shutil.move(str(checkout),str(target))
    return target
