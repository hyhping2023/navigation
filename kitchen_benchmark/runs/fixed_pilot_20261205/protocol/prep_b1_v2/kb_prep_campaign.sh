#!/usr/bin/env bash
set -eu -o pipefail
cd /workspace/navigation/kitchen_benchmark
campaign=runs/fixed_pilot_20261205
debug=runs/prep_control_debug_20261205
old="$campaign/B1-prep-script-11"
new="$debug/B1-prep-script-v2"
archive="$campaign/development/B1-prep-script-11-before-reach-fix"
provenance="$campaign/protocol/prep_b1_v2"
expected=9801d7438045a82d46d14ec32371d5905329c1f25afc8f3498db1bcf6b99ad78
printf '%s  %s\n' "$expected" /tmp/kb_prep_actions.py | sha256sum -c -
python3 - "$old" "$new" "$expected" <<'PY'
import json,sys
from pathlib import Path
from urllib.request import urlopen
p0,p1=map(Path,sys.argv[1:3])
assert json.loads((p0/'result.json').read_text())['final']['success'] is False
assert json.loads((p1/'result.json').read_text())['final']['success'] is True
m=json.loads((p1/'manifest.json').read_text())
assert (m['task'],m['dock_name'],m['seed'],m['baseline'],m['hashes']['kitchen_eval/pilot_actions.py']) == ('B1','prep',11,'script',sys.argv[3])
m=json.load(urlopen('http://127.0.0.1:18779/health',timeout=10))
print('Model:',m['model'],flush=True)
assert 'qwen' in m['model'].lower()
PY
test ! -e "$archive"
test ! -e "$old.v2-stage"
for seed in 11 23 47; do test ! -e "$campaign/B1-prep-vlm-$seed"; done
mkdir -p "$campaign/development" "$provenance"
cp -a "$new" "$old.v2-stage"
mv "$old" "$archive"
mv "$old.log" "$archive/worker.log"
mv "$old.v2-stage" "$old"
cp -p "$debug/v2.log" "$old.log"
cp -p /tmp/kb_prep_actions.py /tmp/kb_prep_control.py /tmp/kb_prep_campaign.sh "$debug/standard_pilot_actions.py" "$provenance/"
sha256sum "$provenance/"*.py "$provenance/"*.sh > "$provenance/files.sha256"
for seed in 11 23 47; do
    out="$campaign/B1-prep-vlm-$seed"
    bash runtime/on_gpu.sh 1 /tmp/kb_prep_control.py --task B1 --dock prep --baseline vlm --seed "$seed" --decisions 12 --seconds 60 --endpoint http://127.0.0.1:18779 --output "$PWD/$out" > "$out.log" 2>&1
    test -s "$out/result.json"
    python3 - "$out" "$expected" <<'PY'
from pathlib import Path
import hashlib,json,sys
p=Path(sys.argv[1]);m=json.loads((p/'manifest.json').read_text())
assert m['hashes']['kitchen_eval/pilot_actions.py']==sys.argv[2]
print(p.name, 'model',m['service']['model'],'result',json.loads((p/'result.json').read_text())['final'], flush=True)
PY
done
