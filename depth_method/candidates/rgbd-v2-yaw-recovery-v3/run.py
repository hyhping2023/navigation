"""Explicit development candidate; the rgbd-v2final release remains frozen."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
D = ROOT/'depth_method'
RELEASE = Path(__file__).resolve().parent
PROFILE = 'depth_method/config/femto_depth_v2_yaw_recovery_v3.json'
sys.path.insert(0, str(D/'scripts'))
import run_v2final as baseline
import current_scene_evaluation as current


def read(path): return json.loads(path.read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path, value): path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def verify():
    baseline.verify()
    manifest = read(RELEASE/'release.json'); hashes = read(RELEASE/'source_sha256.json')
    if manifest['selected_version'] != 'rgbd-v2-yaw-recovery-dev-v3':
        raise ValueError('Unexpected development candidate')
    if sha(Path(__file__)) != manifest['entry_sha256'] or sha(RELEASE/'source_sha256.json') != manifest['source_manifest_sha256']:
        raise ValueError('Candidate registration drift')
    if manifest['baseline_source_manifest_sha256'] != sha(baseline.RELEASE/'source_sha256.json'):
        raise ValueError('Candidate parent release differs')
    if any(sha(RELEASE/'source'/name) != digest for name, digest in hashes.items()):
        raise ValueError('Candidate source changed after registration')
    settings = read(RELEASE/'source'/PROFILE)
    original = read(baseline.RELEASE/'source'/baseline.PROFILE)
    if settings['slam'].pop('stationary_depth_origin_enabled',None) is not True:
        raise ValueError('Depth origin must be explicitly enabled for this candidate')
    if settings['slam'].pop('stationary_rgb_yaw_enabled',None) is not True:
        raise ValueError('RGB pivot yaw must be explicitly enabled for this candidate')
    if settings['slam'].pop('stationary_pivot_during_navigation_enabled',None) is not True:
        raise ValueError('Settled navigation pivot must be explicitly enabled')
    if dict(settings, revision=original['revision']) != original:
        raise ValueError('Candidate changes original algorithm thresholds or settings')
    return manifest, hashes


def prepare(output, case_id):
    result = current.prepare(sys.modules[__name__], output, case_id)
    experiment = read(output/'experiment.json')
    experiment.update(selected_version='rgbd-v2-yaw-recovery-dev-v3',
        released_baseline='rgbd-v2final', candidate_not_default=True,
        algorithm_change='bounded yaw search, adaptive measured depth sampling and calibrated RGB pivot recovery')
    write(output/'experiment.json', experiment)
    override = read(output/'scene_input_override.json')
    override.update(policy_sources_modified=4, policy_sources_added=5,
        candidate_changes_recorded_in='source_sha256.json')
    write(output/'scene_input_override.json', override)
    return result


def native(output, gate, gpu, semantic_gpu):
    if read(output/'experiment.json').get('selected_version') != 'rgbd-v2-yaw-recovery-dev-v3':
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
