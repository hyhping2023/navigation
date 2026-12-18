"""Finish this run's report only after its full causal audit completes."""
from pathlib import Path
import os,json,subprocess,sys,time
O=Path(__file__).resolve().parents[1];read=lambda p:json.loads(p.read_text())
while not (O/'route_continuation_validation.json').exists() or not (O/'verification.json').exists():time.sleep(2)
assert read(O/'route_continuation_validation.json')['passed'] and read(O/'verification.json')['passed']
commands=[('summarize_routes',[sys.executable,str(O/'audit_tools/summarize_routes.py')]),
 ('append_trial_findings',[sys.executable,str(O/'audit_tools/append_trial_findings.py')]),
 ('build_single_report',[sys.executable,str(O/'audit_tools/build_single_report.py'),'--output',str(O)]),
 ('browser_validation',['node',str(O/'audit_tools/validate_report.js'),str(O)])]
checks=[]
for name,command in commands:
 with (O/(name+'.log')).open('w') as log:code=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT).returncode
 checks.append(dict(tool=name,returncode=code));(O/'final_report_status.json').write_text(json.dumps(dict(checks=checks,passed=all(x['returncode']==0 for x in checks)),indent=2)+'\n')
 if code:raise SystemExit(code)
print(json.dumps(dict(passed=True,checks=checks)))
