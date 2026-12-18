"""Generate new clear-spin tasks and freeze the privileged/setup boundary."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from femto_dev.dataset import generate


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    source=ROOT.parent/'classroom_scene/config/rgbd_cases_v4.json'
    manifest=generate(json.loads(source.read_text()))
    manifest['geometry_manifest_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
    (out/'setup_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    requests=[{'id':x['id'],'target':x['warmup_category'] if x.get('warmup_category') else x['target']} for x in manifest['cases']]
    (out/'task_requests.json').write_text(json.dumps(requests,ensure_ascii=False,indent=2)+'\n')
    snapshot=out/'source_snapshot';snapshot.mkdir()
    for path in list((ROOT/'femto_dev').glob('*.py'))+[Path(__file__),ROOT/'config/femto_development_v1.json']:
        shutil.copy2(path,snapshot/path.name)
    print(json.dumps({'output':str(out),'cases':len(manifest['cases']),'rejected_proposals':len(manifest['sampling_rejections']),'minimum_spawn_clearance_m':min(x['spawn_disk_clearance_m'] for x in manifest['cases'])},ensure_ascii=False))


if __name__=='__main__':main()
