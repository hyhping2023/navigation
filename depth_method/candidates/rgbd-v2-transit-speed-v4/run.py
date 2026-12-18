"""Explicit development candidate; the rgbd-v2final release remains frozen."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
D = ROOT/'depth_method'
RELEASE = Path(__file__).resolve().parent
PROFILE = 'depth_method/config/femto_depth_v2_transit_speed_v4.json'
sys.path.insert(0, str(D/'scripts'))
import run_v2final as baseline
import current_scene_evaluation as current


def read(path): return json.loads(path.read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path, value): path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def verify():
    baseline.verify()
    manifest = read(RELEASE/'release.json'); hashes = read(RELEASE/'source_sha256.json')
    if manifest['selected_version'] != 'rgbd-v2-transit-speed-dev-v4':
        raise ValueError('Unexpected development candidate')
    if sha(Path(__file__)) != manifest['entry_sha256'] or sha(RELEASE/'source_sha256.json') != manifest['source_manifest_sha256']:
        raise ValueError('Candidate registration drift')
    if manifest['baseline_source_manifest_sha256'] != sha(baseline.RELEASE/'source_sha256.json'):
        raise ValueError('Candidate parent release differs')
    if any(sha(RELEASE/'source'/name) != digest for name, digest in hashes.items()):
        raise ValueError('Candidate source changed after registration')
    parent = RELEASE.with_name('rgbd-v2-yaw-recovery-v3')
    if manifest['parent_source_manifest_sha256'] != sha(parent/'source_sha256.json'):
        raise ValueError('Development parent registration changed')
    expected = read(parent/'source/depth_method/config/femto_depth_v2_yaw_recovery_v3.json')
    expected['revision'] = manifest['policy_revision']
    expected['stage2_linear_speed_limit_m_s'] = .15
    expected['search']['linear_speeds_m_s'] = [.12, .06]
    expected['depth_v2']['continuous_transit'].update(
        cruise_speed_m_s=.15, maximum_distance_m=.9, lookahead_m=.35,
        unlocalized_target_baseline=dict(cruise_speed_m_s=.12,maximum_distance_m=.6,lookahead_m=.3),
        fixed_tracking_lookahead_for_localized_target=True)
    if read(RELEASE/'source'/PROFILE) != expected:
        raise ValueError('Candidate differs from the explicit speed and checkpoint changes')
    return manifest, hashes


def prepare(output, case_id):
    result = current.prepare(sys.modules[__name__], output, case_id)
    experiment = read(output/'experiment.json')
    experiment.update(selected_version='rgbd-v2-transit-speed-dev-v4',
        released_baseline='rgbd-v2final', candidate_not_default=True,
        algorithm_change='target-qualified fast transit; unchanged unknown-target exploration; bounded endpoint heading guidance')
    write(output/'experiment.json', experiment)
    override = read(output/'scene_input_override.json')
    release = read(RELEASE/'release.json')
    override.update(policy_sources_modified=release['modified_parent_source_files'], policy_sources_added=release['added_parent_source_files'],
        candidate_changes_recorded_in='source_sha256.json')
    write(output/'scene_input_override.json', override)
    return result


def native(output, gate, gpu, semantic_gpu):
    if read(output/'experiment.json').get('selected_version') != 'rgbd-v2-transit-speed-dev-v4':
        raise ValueError('Not a prepared candidate run')
    current.native(sys.modules[__name__], output, gate, gpu, semantic_gpu)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['verify','prepare','native'], default='verify')
    parser.add_argument('--output', type=Path); parser.add_argument('--case-id')
    parser.add_argument('--gate-receipt', type=Path)
    parser.add_argument('--gpu', type=int, default=4); parser.add_argument('--semantic-gpu', type=int, default=6)
    args = parser.parse_args()
    if args.mode == 'verify':
        release, hashes = verify()
        print(json.dumps(dict(candidate=release['selected_version'], source_files=len(hashes),
            released_baseline_unchanged=True, native_actuation_started=False)))
    elif args.mode == 'prepare':
        if args.output is None: parser.error('--output required')
        print(json.dumps(prepare(args.output.resolve(), args.case_id)))
    else:
        if args.output is None: parser.error('--output required')
        native(args.output.resolve(), args.gate_receipt, args.gpu, args.semantic_gpu)


if __name__ == '__main__': main()
