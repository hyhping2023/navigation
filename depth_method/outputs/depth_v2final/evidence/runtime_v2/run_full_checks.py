"""One unchanged strict full suite for the independent runtime implementation."""
from pathlib import Path
import hashlib,json,os,re,shutil,subprocess,sys,xml.etree.ElementTree as ET
H=Path(__file__).resolve().parent;R=H.parents[2];sys.path.insert(0,str(R/'depth_method/scripts'))
from run_nav3d_development import runtime_paths,engineering_gate,protected_assets
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
paths=runtime_paths()+sorted((R/'depth_method/tests').glob('*.py'));before={str(p.relative_to(R)):sha(p) for p in paths}
for p in paths:
 target=H/'engineering_source_snapshot'/p.relative_to(R);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
(H/'engineering_source_sha256.json').write_text(json.dumps(before,indent=2)+'\n')
result=subprocess.run([sys.executable,'-m','pytest','depth_method/tests','-q','--disable-warnings','--junitxml='+str(H/'full_engineering.xml')],cwd=R,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
(H/'full_engineering.log').write_text(result.stdout)
after={str(p.relative_to(R)):sha(p) for p in runtime_paths()+sorted((R/'depth_method/tests').glob('*.py'))}
assert before==after,'Source changed during full checks; do not claim a coherent engineering gate'
gate=engineering_gate(ET.parse(H/'full_engineering.xml').getroot(),result.returncode,'all_checks')
(H/'full_engineering_gate.json').write_text(json.dumps(gate,indent=2)+'\n')
for failure in gate['blocking_failures']:
 for match in re.findall(r"PosixPath\('([^']+)'\)",failure['detail']):
  p=Path(match)
  if p.exists():shutil.copytree(p,H/'full_suite_failure_artifacts'/p.name,symlinks=True,dirs_exist_ok=True)
(H/'protected_assets_after_checks.json').write_text(json.dumps(protected_assets(),indent=2)+'\n')
print(json.dumps({k:gate[k] for k in ['scope','total','passed','failed','all_checks_passed','functional_gate_passed']}),flush=True)
