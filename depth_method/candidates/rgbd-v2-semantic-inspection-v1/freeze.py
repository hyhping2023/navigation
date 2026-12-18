"""Freeze the semantic inspection repair as a child of speed v4."""
from datetime import datetime,timezone
import difflib
import hashlib
import json
from pathlib import Path


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')


def main():
    out=Path(__file__).resolve().parent;parent=out.with_name('rgbd-v2-transit-speed-v4')
    if (out/'release.json').exists():raise ValueError('Already frozen; create another candidate')
    previous=json.loads((parent/'source_sha256.json').read_text())
    assert all(sha(parent/'source'/p)==v for p,v in previous.items())
    hashes={p:sha(out/'source'/p) for p in previous}
    added=['depth_method/config/femto_depth_v2_semantic_inspection_v1.json']
    hashes.update({p:sha(out/'source'/p) for p in added})
    changed=[p for p,v in previous.items() if hashes[p]!=v]
    assert changed==['depth_method/femto_dev/stage2_nav3d.py']
    write(out/'source_sha256.json',hashes)
    diff=[]
    for p in changed:
        diff.extend(difflib.unified_diff((parent/'source'/p).read_text().splitlines(True),
            (out/'source'/p).read_text().splitlines(True),fromfile='parent/'+p,tofile='candidate/'+p))
    (out/'implementation_diff.patch').write_text(''.join(diff))
    write(out/'release.json',dict(selected_version='rgbd-v2-semantic-inspection-dev-v1',
        policy_revision='rgbd-v2-semantic-inspection-dev-v1',release_kind='independent_development_candidate',
        source_manifest_sha256=sha(out/'source_sha256.json'),entry_sha256=sha(out/'run.py'),
        baseline_source_manifest_sha256=sha(out/'baseline_source_sha256.json'),
        parent_source_manifest_sha256=sha(parent/'source_sha256.json'),
        frozen_source_files=len(hashes),modified_parent_source_files=len(changed),
        added_parent_source_files=len(added),modified_parent_paths=changed,added_parent_paths=added,
        algorithm_changed=True,speed_parameters_changed=False,localization_or_collision_thresholds_changed=False,
        original_observation_and_case_budgets_changed=False,default_release_changed=False,
        real_time_accepted=False,hardware_accepted=False,created_utc=datetime.now(timezone.utc).isoformat()))
    print(json.dumps(dict(source_files=len(hashes),changed=changed,added=added)))


if __name__=='__main__':main()
