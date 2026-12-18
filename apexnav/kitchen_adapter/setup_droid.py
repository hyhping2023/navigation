"""Build pinned DROID-SLAM extensions in this adapter's Python environment."""

from pathlib import Path
import argparse
import os
import re
import ast
import platform
import shutil
import tempfile
import subprocess
import sys
from .third_party import ensure_source


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda-home",default="/usr/local/cuda-12.8")
    parser.add_argument("--arch",default="8.9")
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    droid=ensure_source("DROID-SLAM",recursive=True)
    setup=droid/"thirdparty/lietorch/setup.py"
    text=setup.read_text()
    # Upstream hardcodes sm_60/61/70/75 and ignores TORCH_CUDA_ARCH_LIST.
    # Removing only those flags lets PyTorch select the requested actual GPU.
    text=re.sub(r"\s*'-gencode=arch=compute_\d+,code=(?:sm|compute)_\d+',?", "",text)
    # DROID imports only Lie group operations. The separate Lietorch extras
    # extension serves unrelated solvers and is not imported by its main package.
    tree=ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node,ast.keyword) and node.arg=="ext_modules":
            extras=[item for item in node.value.elts if isinstance(item,ast.Call) and
                item.args and isinstance(item.args[0],ast.Constant) and item.args[0].value=="lietorch_extras"]
            for item in reversed(extras):
                lines=text.splitlines(keepends=True)
                text="".join(lines[:item.lineno-1]+lines[item.end_lineno:])
            break
    setup.write_text(text)
    environment=os.environ.copy()
    environment.update(CUDA_HOME=args.cuda_home,TORCH_CUDA_ARCH_LIST=args.arch,MAX_JOBS="2")
    for package in (droid/"thirdparty/lietorch",):
        subprocess.run([sys.executable,"-m","pip","install","--no-build-isolation","--no-deps",str(package)],env=environment,check=True)
    libc=tuple(int(part) for part in platform.libc_ver()[1].split(".")[:2])
    compatible=False
    if libc >= (2,32):
        binary=subprocess.run([sys.executable,"-m","pip","install","--no-deps","--no-index",
            "--find-links","https://data.pyg.org/whl/torch-2.7.0+cu128.html","torch_scatter==2.1.2"],env=environment)
        compatible=binary.returncode==0 and subprocess.run([sys.executable,"-c","import torch; import torch_scatter"],env=environment).returncode==0
    if not compatible:
        with tempfile.TemporaryDirectory(prefix="apexnav_scatter_build_") as temporary:
            local=Path(temporary)/"torch_scatter"
            shutil.copytree(droid/"thirdparty/pytorch_scatter",local,ignore=shutil.ignore_patterns(".git","build","*.egg-info","__pycache__"))
            subprocess.run([sys.executable,"-m","pip","install","--force-reinstall","--no-build-isolation","--no-deps",str(local)],env=environment,check=True)
    subprocess.run([sys.executable,"-m","pip","install","--no-build-isolation","--no-deps",str(droid)],env=environment,check=True)
    subprocess.run([sys.executable,"-m","pip","install","pillow-heif"],check=True)


if __name__=="__main__": main()
