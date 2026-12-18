#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${TRAIN_PYTHON:-/home/data/huangyehua/miniconda3/envs/train/bin/python}"
if [ ! -d third_party/sam3/.git ]; then
  git clone https://github.com/facebookresearch/sam3.git third_party/sam3
fi
# This shared NFS uses nobody ownership. The host's Git 2.25 backport requires
# an exact global safe.directory entry; command-line -c is insufficient.
task_sam_repo="$(realpath third_party/sam3)"
if ! git config --global --get-all safe.directory | rg -Fxq "$task_sam_repo"; then
  git config --global --add safe.directory "$task_sam_repo"
fi
git -C "$task_sam_repo" checkout 7f473cfd983d5eb43040ff608f66bff0d7bdcb53
mkdir -p rgbnav/weights
for task_resource in ml-depth-pro DROID-SLAM; do
  if [ ! -e "third_party/$task_resource" ]; then
    ln -s "$(realpath "../apexnav/third_party/$task_resource")" "third_party/$task_resource"
  fi
done
for task_weight in depth_pro.pt droid.pth; do
  if [ ! -e "rgbnav/weights/$task_weight" ]; then
    ln -s "$(realpath "../apexnav/kitchen_adapter/weights/$task_weight")" "rgbnav/weights/$task_weight"
  fi
done
if [ ! -e rgbnav/weights/blip2_itm ]; then
  ln -s "$(realpath ../apexnav/kitchen_adapter/weights/Salesforce--blip2-itm-vit-g--520bf73fd0ef)" rgbnav/weights/blip2_itm
fi
"$python_bin" -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install --no-deps -e third_party/sam3
.venv/bin/python scripts/download_sam31.py
