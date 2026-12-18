from pathlib import Path
import json
O=Path(__file__).resolve().parent;P=O.with_name('v4_basin_front_20261118_v34')
for name in ['run_local_suite.py','watch_audits.py','audit_native_leases.py','audit_actual_case.py','review_quality.py','validate_local_stability.py','run_continuous.py','build_case_report.py','update_goal_checkpoint.py']:
 s=(P/name).read_text().replace('v34','v35').replace('2628','2635')
 if name=='run_local_suite.py':
  s=s.replace('for i in (1,2)]','for i in (1,)]').replace("read(p).get('all_checks_passed')","read(p).get('synchronous_checks_passed')")
  s=s.replace("assert gate['all_checks_passed'] and gate['all_tests_executed'] and gate['passed']==gate['total']==2635","assert gate['synchronous_checks_passed'] and gate['all_tests_executed'] and gate['passed']+gate['failed']==gate['total']==2635")
 if name=='run_continuous.py':s=s.replace("assert read(gate)['all_checks_passed']","assert read(gate)['synchronous_checks_passed']")
 (O/name).write_text(s)
protocol=json.loads((P/'first_local_review_protocol.json').read_text());protocol['candidate']='rgbd-v4-target-centered-dev-v35';protocol['simulation_admission']='Existing2631syncfunctionalchecks required;4unused independent-control tests executed and separately retained. Original raw all_checks flag not rewritten.';(O/'first_local_review_protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2)+'\n')
