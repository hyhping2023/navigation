"""Canonical frozen RGB-D v2 entry. Verify/prepare never start inference or motion."""
import argparse,hashlib,importlib.util,json,os,shutil,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
D=ROOT/'depth_method';RELEASE=D/'releases/rgbd-v2final'
PROFILE='depth_method/config/femto_depth_v2_staged_recovery_v18.json'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,value):p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')

def verify():
    manifest=read(RELEASE/'release.json');hashes=read(RELEASE/'source_sha256.json')
    if manifest['selected_version']!='rgbd-v2final':raise ValueError('Unexpected frozen release')
    if sha(Path(__file__))!=manifest['entry_sha256']:raise ValueError('Final entry drift')
    if sha(RELEASE/'source_sha256.json')!=manifest['source_manifest_sha256']:raise ValueError('Source manifest drift')
    errors=[name for name,digest in hashes.items() if sha(RELEASE/'source'/name)!=digest]
    for name,digest in manifest['required_assets_sha256'].items():
        if sha(ROOT/name)!=digest:errors.append(name)
    if errors:raise ValueError('Frozen release drift: '+repr(errors))
    if (D/'config/method.json').read_bytes()!=(D/'config/method_v2final.json').read_bytes():raise ValueError('Canonical/default profile mismatch')
    if sha(D/'config/method_v2final.json')!=hashes[PROFILE]:raise ValueError('v18 parameters changed')
    if read(D/'final_selection.json')['selected_version']!='rgbd-v2final':raise ValueError('Final selection mismatch')
    for name in ['our_method/third_party/sam3','our_method/rgbnav/weights']:
        if not (RELEASE/'source'/name).is_dir():raise ValueError('Missing original model dependency: '+name)
    return manifest,hashes

def prepare(output,case_id):
    manifest,hashes=verify();cases=read(D/'assets/validation/full36_cases.json')
    case=next((c for c in cases['cases'] if c['id']==case_id),None)
    if case is None:raise ValueError('Case not in original evaluation inputs: '+case_id)
    output=output.resolve()
    if (D/'outputs/depth_v2final').resolve() in [output,*output.parents] or RELEASE.resolve() in [output,*output.parents]:
        raise ValueError('New preparation cannot overwrite frozen release/evidence')
    output.mkdir(parents=True,exist_ok=False)
    shutil.copytree(RELEASE/'source',output/'frozen_source',symlinks=True)
    write(output/'frozen_source_sha256.json',hashes)
    write(output/'setup_manifest.json',dict(cases,cases=[case]))
    experiment=dict(selected_version='rgbd-v2final',revision=manifest['policy_revision'],config=PROFILE,
        cases=[case_id],native_seconds_limit=120.,validation_scope='all_checks',
        release_manifest_sha256=sha(RELEASE/'release.json'),source_files=len(hashes),
        inference_pauses_simulation=True,real_time_accepted=False,navigation_acceptance=False,
        automatic_retry=False,prepared_only=True,native_actuation_started=False)
    write(output/'experiment.json',experiment)
    write(output/'engineering_gate_required.json',dict(status='not_run',scope='all_checks',all_checks_passed=False,
        release_manifest_sha256=experiment['release_manifest_sha256'],source_sha256=hashes,
        historical_v18_three_passes_do_not_bypass_current_engineering_checks=True))
    return dict(prepared=str(output),case=case_id,model_calls=0,native_actuation_started=False,
        requires_current_all_checks_receipt=True,real_time_accepted=False)

def native(output,gate_path,gpu,semantic_gpu):
    manifest,hashes=verify();output=output.resolve();experiment=read(output/'experiment.json')
    if gate_path is None:raise ValueError('Current strict all_checks receipt required; historical timing failures remain unaccepted')
    gate=read(gate_path)
    if (gate.get('scope')!='all_checks' or gate.get('all_checks_passed') is not True or
            gate.get('release_manifest_sha256')!=sha(RELEASE/'release.json') or gate.get('source_sha256')!=hashes):
        raise ValueError('Strict all_checks/source gate not passed for this frozen release; no model or motion started')
    if (experiment.get('release_manifest_sha256')!=sha(RELEASE/'release.json') or
            experiment.get('revision')!=manifest['policy_revision'] or experiment.get('config')!=PROFILE or
            experiment.get('validation_scope')!='all_checks' or experiment.get('native_seconds_limit')!=120.):
        raise ValueError('Prepared final experiment changed')
    if read(output/'frozen_source_sha256.json')!=hashes:raise ValueError('Prepared source manifest differs')
    if any(sha(output/'frozen_source'/name)!=digest for name,digest in hashes.items()):raise ValueError('Prepared source changed')
    expected=read(D/'assets/validation/full36_cases.json');selected=read(output/'setup_manifest.json')
    if selected['cases']!=[next(c for c in expected['cases'] if c['id']==name) for name in experiment['cases']]:
        raise ValueError('Original case conditions changed')
    write(output/'engineering_gate.json',gate)
    module_path=RELEASE/'source/depth_method/scripts/run_nav3d_development.py'
    spec=importlib.util.spec_from_file_location('frozen_depth_v2final_runner',module_path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.ROOT=ROOT;module.PYTHON=ROOT/'our_method/.venv/bin/python'
    module.native(output,[gpu],semantic_gpu)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['verify','prepare','native'],default='verify')
    p.add_argument('--output',type=Path);p.add_argument('--case-id')
    p.add_argument('--suite',choices=['current','historical36'],default='current',
        help='Current scanned kitchen20; historical36 is explicit reproduction only')
    p.add_argument('--gate-receipt',type=Path);p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--semantic-gpu',type=int,default=6);a=p.parse_args()
    if a.mode=='verify':
        m,h=verify();result=dict(selected_version=m['selected_version'],policy_revision=m['policy_revision'],
            frozen_source_files=len(h),source_and_inputs_verified=True,native_actuation_started=False,
            realtime_accepted=False,scope='Frozen simulation baseline; one known case3/3, not full36/hardware/realtime acceptance')
        if a.suite=='current':
            import current_scene_evaluation as current
            selected,cases=current.verify_current(sys.modules[__name__])
            result.update(evaluation_scene=selected['selected_scene'],evaluation_cases=len(cases['cases']),
                current_scene_navigation_runs=selected.get('navigation_runs',0))
    else:
        if a.output is None:p.error('--output required')
        if a.suite=='current':
            import current_scene_evaluation as current
            if a.mode=='prepare':result=current.prepare(sys.modules[__name__],a.output,a.case_id)
            else:
                current.native(sys.modules[__name__],a.output,a.gate_receipt,a.gpu,a.semantic_gpu)
                result=dict(status='native_execution_finished',real_time_accepted=False)
        elif a.mode=='prepare':result=prepare(a.output,a.case_id or 'door_cold_start_09')
        else:native(a.output,a.gate_receipt,a.gpu,a.semantic_gpu);result=dict(status='native_execution_finished',real_time_accepted=False)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
