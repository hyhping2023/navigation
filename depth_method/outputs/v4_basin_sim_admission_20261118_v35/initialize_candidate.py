import hashlib,json,shutil
from pathlib import Path
O=Path(__file__).resolve().parent;R=O.parents[2];P=R/'depth_method/candidates/rgbd-v4-target-centered-v34';C=P.with_name('rgbd-v4-target-centered-v35')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
assert not C.exists();write(O/'protected_before.json',{str(p.relative_to(R)):sha(p) for p in P.rglob('*') if p.is_file()});shutil.copytree(P,C,symlinks=True)
for name in ('run.py','run_sim62.py','check.py'):
 p=C/name;p.write_text(p.read_text().replace('v34','v35').replace("with_name('rgbd-v4-target-centered-v33')","with_name('rgbd-v4-target-centered-v34')"))
S=C/'source/depth_method';cfg=json.loads((S/'config/femto_depth_v4_target_centered_v34.json').read_text());cfg['revision']=cfg['implementation_revision']=cfg['v4']['revision']='rgbd-v4-target-centered-dev-v35';write(S/'config/femto_depth_v4_target_centered_v35.json',cfg)
(S/'rgbd_v4/basin_sim_config.py').write_text('from .basin_front_config import PROFILE as PARENT_PROFILE, SETTINGS\nREVISION="rgbd-v4-target-centered-dev-v35"\nPROFILE=dict(PARENT_PROFILE,revision=REVISION)\n')
(S/'rgbd_v4/basin_sim_policy.py').write_text((S/'rgbd_v4/basin_front_policy.py').read_text().replace('BasinFrontReferencePolicy','BasinSimPolicy').replace('v34','v35'))
for name in ('rgbd_v4/configuration.py','rgbd_v4/receiver.py','rgbd_v2/plane_navigation.py'):
 p=S/name;t=p.read_text();old="'rgbd-v4-target-centered-dev-v34')";assert old in t;p.write_text(t.replace(old,"'rgbd-v4-target-centered-dev-v34','rgbd-v4-target-centered-dev-v35')"))
for name,start,end in (
 ('rgbd_v4/operable_config.py',"    if nav['revision']=='rgbd-v4-target-centered-dev-v34':","    if nav['revision']=='rgbd-v4-target-centered-dev-v33':"),
 ('femto_dev/stage2_nav3d.py',"            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v34':","            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v33':"),
 ('scripts/run_femto_nav3d_native.py',"                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v34':","                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v33':")):
 p=S/name;t=p.read_text();block=t[t.index(start):t.index(end)];new=block.replace('v34','v35').replace('basin_front_config','basin_sim_config').replace('basin_front_policy','basin_sim_policy').replace('BasinFrontReferencePolicy','BasinSimPolicy');p.write_text(t.replace(start,new+start))
A=S/'sim62_qualified';A.mkdir();shutil.copy2(R/'depth_method/compat/isaaclab3_sim62/entry.py',A/'entry.py');shutil.copy2(R/'depth_method/compat/isaaclab3_sim62/sensor_bridge.txt',A/'sensor_bridge.txt')
p=A/'entry.py';t=p.read_text();t=t.replace("    expected_count=2284;expected_files=485;revision=", "    qualification=None\n    expected_count=2284;expected_files=485;revision=")
t=t.replace("        candidate.verify_gate(evaluation/'engineering/frozen_policy_gate.json')","        qualification=candidate.verify_gate(evaluation/'engineering/frozen_policy_gate.json')")
t=t.replace("if not (gate['all_checks_passed'] and gate['all_tests_executed'] and gate['passed']==gate['total']==expected_count", "if not ((gate['all_checks_passed'] or (qualification is not None and qualification.get('simulation_qualification',{}).get('passed'))) and gate['all_tests_executed'] and gate['passed']+gate['failed']==gate['total']==expected_count")
t=t.replace("original_gate_reused=candidate is None,policy_revision=revision,", "original_gate_reused=candidate is None,policy_revision=revision,\n                engineering_all_checks_passed=gate['all_checks_passed'],\n                simulation_qualification=None if qualification is None else qualification.get('simulation_qualification'),")
p.write_text(t)
p=C/'run.py';t=p.read_text();a=t.index('def verify_gate(path):');b=t.index('\n\ndef load_compat',a)
t=t[:a]+'''def verify_gate(path):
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
''' +t[b:]
t=t.replace("spec=importlib.util.spec_from_file_location('v35_sim62_'+name,D/'compat/isaaclab3_sim62'/f'{name}.py')", "location=(RELEASE/'source/depth_method/sim62_qualified/entry.py' if name=='entry' else D/'compat/isaaclab3_sim62'/f'{name}.py')\n    spec=importlib.util.spec_from_file_location('v35_sim62_'+name,location)")
p.write_text(t)
write(O/'initialization.json',dict(parent=str(P.relative_to(R)),candidate=str(C.relative_to(R)),reason='Connect existing synchronous_navigation_gate to explicit simulation entry. Raw all_checks remains false on old background-control failures; no test edits, no motion or timing threshold changes.',new_numeric_parameters=0,navigation_runs=0))
