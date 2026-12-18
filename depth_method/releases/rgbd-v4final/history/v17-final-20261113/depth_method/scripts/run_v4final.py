"""User-frozen RGB-D final entry; verify/prepare never start motion or models."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]

def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def verified_entry():
    selection=read(ROOT/'depth_method/v4_final_selection.json')
    if selection['selected_version']!='rgbd-v4final':raise ValueError('Unexpected final selection')
    if sha(Path(__file__))!=selection['entry_sha256']:raise ValueError('Final entry changed')
    path=ROOT/selection['release']
    if sha(path)!=selection['release_sha256']:raise ValueError('Final registration changed')
    release=read(path)
    if release['selected_version']!='rgbd-v4final' or release['underlying_policy']!=selection['policy_revision']:
        raise ValueError('Final policy binding differs')
    for key in ('runtime_entry','runtime_release','runtime_source_manifest','runtime_test_manifest'):
        if sha(ROOT/release[key])!=release[key+'_sha256']:raise ValueError('Frozen final dependency changed: '+key)
    gate=ROOT/release['engineering']['receipt']
    if sha(gate)!=release['engineering']['sha256']:raise ValueError('Final engineering receipt changed')
    receipt=read(gate)
    if not (receipt['all_checks_passed'] and receipt['all_tests_executed'] and
            receipt['passed']==receipt['total']==release['engineering']['total'] and
            receipt['source_sha256']==read(ROOT/release['runtime_source_manifest'])):
        raise ValueError('Complete matching engineering checks required')
    spec=importlib.util.spec_from_file_location('frozen_rgbd_v4_final_runtime',ROOT/release['runtime_entry'])
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    manifest,hashes=module.verify()
    if manifest['policy_revision']!=release['underlying_policy'] or len(hashes)!=release['source_files']:
        raise ValueError('Final runtime differs from its registration')
    return release,module

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['verify','prepare','native'],default='verify')
    parser.add_argument('--output',type=Path);parser.add_argument('--case-id')
    parser.add_argument('--gate-receipt',type=Path)
    parser.add_argument('--gpu',type=int,default=1);parser.add_argument('--semantic-gpu',type=int,default=4)
    args=parser.parse_args();release,entry=verified_entry()
    if args.mode=='verify':
        result=dict(selected_version='rgbd-v4final',policy_revision=release['underlying_policy'],
            frozen_source_files=release['source_files'],engineering_passed=release['engineering']['passed'],
            engineering_total=release['engineering']['total'],navigation_completed_results=0,
            source_verified=True,native_actuation_started=False,model_calls=0,
            real_time_accepted=False,hardware_accepted=False)
    elif args.mode=='prepare':
        if args.output is None:parser.error('--output required')
        result=entry.prepare(args.output.resolve(),args.case_id)
    else:
        if args.output is None:parser.error('--output required')
        if args.gate_receipt is None:parser.error('--gate-receipt required')
        entry.native(args.output.resolve(),args.gate_receipt,args.gpu,args.semantic_gpu)
        result=dict(status='native_execution_finished',real_time_accepted=False)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
