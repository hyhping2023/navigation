from pathlib import Path
import json
O=Path(__file__).resolve().parent;P=O.with_name('v4_basin_sim_admission_20261118_v35')
for name in ['run_local_suite.py','watch_audits.py','watch_artifacts.py','audit_native_leases.py','audit_actual_case.py','review_quality.py','validate_local_stability.py','run_continuous.py','build_case_report.py','update_goal_checkpoint.py','validate_case_report.js']:
 s=(P/name).read_text().replace('v35','v36').replace('2635','2643')
 if name=='run_local_suite.py':
  s=s.replace("    save();began=time.monotonic()", "    save();began=time.monotonic()\n    prior_status=OUT.with_name('v4_basin_sim_admission_20261118_v35')/'local_suite_status.json'\n    while not read(prior_status).get('owned_processes_exited'):\n        if time.monotonic()-began>2700:raise TimeoutError('Prior v35 owned services not finished')\n        time.sleep(.5)\n    began=time.monotonic()")
 if name=='update_goal_checkpoint.py':s=s.replace("'kitchen20_sim62_sink03_v33_local_20261118_r1',*", "'kitchen20_sim62_sink03_v33_local_20261118_r1','kitchen20_sim62_sink03_v35_local_20261118_r1',*")
 (O/name).write_text(s)
protocol=json.loads((P/'first_local_review_protocol.json').read_text());protocol['candidate']='rgbd-v4-target-centered-dev-v36';protocol['policy_reference']='Original complete reference geometry and actual semantic sources retain timestamps. Current registered-depth observations may maintain same-basin identity through measured3Dsurface association, explicitly labeled as depth witnesses. No fake semantic detections.';protocol['simulation_admission']='Originalcomplete2643tests execute;2639applicable mustpass;4removed-process results retained.';(O/'first_local_review_protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2)+'\n')
