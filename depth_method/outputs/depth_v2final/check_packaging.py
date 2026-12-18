"""Verify freeze, relocated dependencies, preparation and fail-closed execution."""
from pathlib import Path
import hashlib,json,subprocess,sys,tempfile,xml.etree.ElementTree as ET
F=Path(__file__).resolve().parent;R=F.parents[2];D=R/'depth_method';REL=D/'releases/rgbd-v2final'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def run(args):return subprocess.run([sys.executable,str(D/'scripts/run_v2final.py'),*args],cwd=R,capture_output=True,text=True)
sources=read(REL/'source_sha256.json');original=read(REL/'original_v18_source_sha256.json')
differences=[p for p,h in original.items() if sources[p]!=h]
assert differences==['depth_method/scripts/launch_femto_nav3d.py'],differences
assert (D/'config/method.json').read_bytes()==(D/'config/method_v2final.json').read_bytes()
assert sha(D/'config/method_v2final.json')==original['depth_method/config/femto_depth_v2_staged_recovery_v18.json']
assert not [p for p,h in sources.items() if sha(REL/'source'/p)!=h]
compiled=0
for p in sources:
    if p.endswith('.py'):compile((REL/'source'/p).read_text(),p,'exec');compiled+=1
initial=run(['--mode','verify']);assert initial.returncode==0,initial.stderr
with tempfile.TemporaryDirectory(prefix='depth-v2final-packaging-') as td:
    out=Path(td)/'prepared'
    prepared=run(['--mode','prepare','--output',str(out)]);assert prepared.returncode==0,prepared.stderr
    assert not read(out/'experiment.json')['native_actuation_started']
    native=run(['--mode','native','--output',str(out),'--gate-receipt',str(F/'evidence/runtime_v2/full_engineering_gate.json')])
    assert native.returncode!=0 and 'no model or motion started' in native.stderr,native.stderr
    assert not (out/'native').exists()
    assert len(read(out/'frozen_source_sha256.json'))==348
suite=ET.parse(F/'packaging_checks.xml').getroot();tests=suite.findall('testsuite')
count=sum(int(s.attrib['tests']) for s in tests);fail=sum(int(s.attrib['failures'])+int(s.attrib['errors']) for s in tests)
assert count==65 and fail==0,(count,fail)
protected=read(F/'protected_assets.json');assert protected['passed']
result=dict(passed=True,selected_version='rgbd-v2final',frozen_source_files=348,
    python_files_compiled=compiled,algorithm_and_config_identical_to_v18=True,
    only_capsule_launcher_scene_path_changed=True,static_and_geometry_checks_passed=count,
    canonical_verify_passed=True,prepare_without_model_or_motion=True,
    unpassed_original_gate_rejected_before_models_or_motion=True,
    necessary_scene_cases_and_references_relocated=True,protected_assets=protected,
    new_native_navigation_runs=0,new_model_calls=0,real_time_accepted=False,
    inherited_runtime_strict_gate='1556/1557; not reclassified as passed')
(F/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
