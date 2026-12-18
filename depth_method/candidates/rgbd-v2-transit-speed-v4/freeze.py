"""Register an explicit development snapshot without modifying its parent."""
from datetime import datetime, timezone
import difflib
import hashlib
import json
from pathlib import Path


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path, value): path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def main():
    candidate=Path(__file__).resolve().parent;parent=candidate.with_name('rgbd-v2-yaw-recovery-v3')
    if (candidate/'release.json').exists(): raise RuntimeError('Already frozen; create a new candidate for further edits')
    previous=json.loads((parent/'source_sha256.json').read_text())
    assert all(sha(parent/'source'/name)==value for name,value in previous.items())
    hashes={name:sha(candidate/'source'/name) for name in previous}
    added=['depth_method/config/femto_depth_v2_transit_speed_v1.json',
        'depth_method/femto_dev/stage2_motion_limits.py',
        'depth_method/config/femto_depth_v2_transit_speed_v2.json',
        'depth_method/femto_dev/stage2_receiver.py',
        'depth_method/config/femto_depth_v2_transit_speed_v3.json',
        'depth_method/rgbdnav/control_lease.py',
        'depth_method/config/femto_depth_v2_transit_speed_v4.json']
    hashes.update({name:sha(candidate/'source'/name) for name in added})
    changed=[name for name,value in previous.items() if hashes[name]!=value]
    write(candidate/'source_sha256.json',hashes)
    diffs=[]
    for name in changed:
        diffs.extend(difflib.unified_diff((parent/'source'/name).read_text().splitlines(True),
            (candidate/'source'/name).read_text().splitlines(True),fromfile='parent/'+name,tofile='candidate/'+name))
    (candidate/'implementation_diff.patch').write_text(''.join(diffs))
    write(candidate/'config_changes.json',dict(parent='rgbd-v2-yaw-recovery-dev-v3',
        stage2_maximum_linear_speed_m_s=[.12,.15],search_linear_speeds_m_s=[[.12,.06],[.12,.06]],
        continuous_checkpoint_distance_m=[.6,.9],continuous_lookahead_m=[.3,.35],
        cruise_speed_m_s=[.12,.15],unlocalized_target_transit_unchanged=True,
        fast_transit_requires_metric_target=True,endpoint_heading_uses_fixed_lookahead=True,
        stage3_maximum_linear_speed_m_s=.03,
        execution_acceleration_or_lease_changed=False,collision_thresholds_changed=False,
        localization_thresholds_changed=False,scene_or_scoring_changed=False))
    write(candidate/'release.json',dict(selected_version='rgbd-v2-transit-speed-dev-v4',
        policy_revision='rgbd-v2-transit-speed-dev-v4',release_kind='independent_development_candidate',
        source_manifest_sha256=sha(candidate/'source_sha256.json'),entry_sha256=sha(candidate/'run.py'),
        baseline_source_manifest_sha256=sha(candidate/'baseline_source_sha256.json'),
        parent_source_manifest_sha256=sha(parent/'source_sha256.json'),frozen_source_files=len(hashes),
        modified_parent_source_files=len(changed),added_parent_source_files=len(added),
        modified_parent_paths=changed,added_parent_paths=added,algorithm_changed=True,
        speed_and_checkpoint_parameters_changed=True,control_dependency_separation=True,localization_or_collision_thresholds_changed=False,
        default_release_changed=False,real_time_accepted=False,hardware_accepted=False,
        created_utc=datetime.now(timezone.utc).isoformat()))
    print(json.dumps(dict(source_files=len(hashes),changed=changed,added=added)),flush=True)


if __name__=='__main__': main()
