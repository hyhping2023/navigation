"""Explicit development candidate; the rgbd-v4final release remains frozen."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
D = ROOT/'depth_method'
RELEASE = Path(__file__).resolve().parent
PROFILE = 'depth_method/config/femto_depth_v4_target_centered_v37.json'
sys.path.insert(0, str(D/'scripts'))
import run_v2final as baseline
sys.path.insert(0,str(RELEASE/'source/depth_method/scripts'))
import synchronous_scene_evaluation as current


def read(path): return json.loads(path.read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path, value): path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def verify():
    baseline.verify()
    manifest = read(RELEASE/'release.json'); hashes = read(RELEASE/'source_sha256.json')
    if manifest['selected_version'] != 'rgbd-v4-target-centered-dev-v37':
        raise ValueError('Unexpected development candidate')
    if sha(Path(__file__)) != manifest['entry_sha256'] or sha(RELEASE/'source_sha256.json') != manifest['source_manifest_sha256']:
        raise ValueError('Candidate registration drift')
    if sha(RELEASE/'run_sim62.py')!=manifest['sim62_entry_sha256']:
        raise ValueError('Candidate Sim 6.2 entry changed')
    if manifest['baseline_source_manifest_sha256'] != sha(baseline.RELEASE/'source_sha256.json'):
        raise ValueError('Candidate parent release differs')
    if any(sha(RELEASE/'source'/name) != digest for name, digest in hashes.items()):
        raise ValueError('Candidate source changed after registration')
    parent = RELEASE.with_name('rgbd-v4-target-centered-v36')
    if manifest['parent_source_manifest_sha256'] != sha(parent/'source_sha256.json'):
        raise ValueError('Development parent registration changed')
    if sha(RELEASE/'expected_test_cases.json') != manifest['expected_test_cases_sha256']:
        raise ValueError('Required test manifest changed')
    sys.path[:0] = [str(RELEASE/'source/depth_method'),str(RELEASE/'source/our_method')]
    from femto_dev.stage2_nav3d import load_nav3d
    from rgbd_v4.configuration import validate
    validate(load_nav3d(RELEASE/'source'/PROFILE))
    return manifest, hashes


def verify_gate(path):
    _,hashes=verify();gate=read(path)
    count=len(read(RELEASE/'expected_test_cases.json'))
    if not (gate.get('all_tests_executed') and gate.get('passed',-1)+gate.get('failed',-1)==gate.get('total')==count and
        gate.get('source_sha256')==hashes and gate.get('release_manifest_sha256')==sha(RELEASE/'release.json') and
        gate.get('expected_test_cases_sha256')==sha(RELEASE/'expected_test_cases.json') and
        gate.get('engineering_xml_sha256')==sha(Path(path).parent/'engineering_tests.xml')):
        raise ValueError('Matching complete executed candidate engineering gate required')
    sys.path.insert(0,str(RELEASE/'source/depth_method'))
    from rgbd_v4.simulated_admission import qualify
    config=read(RELEASE/'source'/PROFILE)
    expected=read(RELEASE/'expected_test_cases.json')
    qualification=qualify(gate,Path(path).parent/'engineering_tests.xml',expected,config)
    return dict(gate,simulation_qualification=qualification)


def load_compat(name):
    import importlib.util
    location=(RELEASE/'source/depth_method/sim62_qualified/entry.py' if name=='entry' else D/'compat/isaaclab3_sim62'/f'{name}.py')
    spec=importlib.util.spec_from_file_location('v37_sim62_'+name,location)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def prepare_sim62(output,case_id,gate):
    if not case_id:raise ValueError('An explicit case-id is required for candidate preparation')
    return load_compat('prepare').prepare_output(output,[case_id],sys.modules[__name__],gate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['verify','prepare'], default='verify')
    parser.add_argument('--output', type=Path); parser.add_argument('--case-id')
    parser.add_argument('--gate-receipt', type=Path)
    args = parser.parse_args()
    if args.mode == 'verify':
        release, hashes = verify()
        print(json.dumps(dict(candidate=release['selected_version'], source_files=len(hashes),
            released_baseline_unchanged=True, native_actuation_started=False)))
    elif args.mode == 'prepare':
        if args.output is None or args.gate_receipt is None or args.case_id is None:
            parser.error('--output, --case-id and --gate-receipt required')
        prepare_sim62(args.output.resolve(), args.case_id,args.gate_receipt)


if __name__ == '__main__': main()
