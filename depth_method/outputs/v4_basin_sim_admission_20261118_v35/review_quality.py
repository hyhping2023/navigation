"""Independent experiment review. Never modifies controller result or gates."""
import argparse,hashlib,json,math
from pathlib import Path
parser=argparse.ArgumentParser();parser.add_argument('--case',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--visible-basin-reviewed',action='store_true');a=parser.parse_args();case=a.case
read=lambda p:json.loads(p.read_text());r=read(case/'result.json');g=read(case/'operable_geometry_eval_only.json')['final_score'];runtime=read(case/'actual_runtime_validation.json')
gap=g['physical_body_to_workarea_gap_m'];yaw=abs(math.degrees(g['independent_front_yaw_error_rad']));center=g['independent_center_error_normalized']
checks=dict(controller_arrived=r['outcome']=='arrived_rgbd_confirmed',no_contact=len(r['contacts'])==0,
 original_physical_gap=.15<=gap<=.30,original_physical_front_yaw=yaw<=5.,
 independent_projected_center=abs(center)<=.05,target_visible=g['target_visible'],
 runtime_contract_passed=runtime['passed'],actual_arrival_stopping_verified=(r['outcome']=='arrived_rgbd_confirmed' and runtime['passed']),visible_basin_manually_reviewed=a.visible_basin_reviewed)
v=dict(passed=all(checks.values()),scope='Independent first parking quality review; original controller outcome preserved',result_sha256=hashlib.sha256((case/'result.json').read_bytes()).hexdigest(),checks=checks,physical_gap_m=gap,original_front_yaw_error_deg=yaw,required_front_yaw_deg=5.,independent_center_error=center,native_replay_pending=not(case/'native_lease_validation.json').exists(),no_policy_ground_truth_input=True)
a.output.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');print(json.dumps(v))
