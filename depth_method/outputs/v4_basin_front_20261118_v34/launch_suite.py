from pathlib import Path
import json
O=Path(__file__).resolve().parent;P=O.with_name('v4_basin_parked_20261118_v33')
for name in ['run_local_suite.py','watch_audits.py']:
 text=(P/name).read_text().replace('v33','v34').replace('2620','2628');(O/name).write_text(text)
(O/'audit_native_leases.py').write_text((P/'audit_native_leases.py').read_text())
(O/'audit_actual_case.py').write_text((P/'audit_actual_case.py').read_text())
protocol=json.loads((P/'first_local_review_protocol.json').read_text());protocol['candidate']='rgbd-v4-target-centered-dev-v34';(O/'first_local_review_protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2)+'\n')
