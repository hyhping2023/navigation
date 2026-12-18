import hashlib,json,math
from pathlib import Path
O=Path(__file__).resolve().parent;R=O.parents[2]
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
s=read(O/'local_suite_status.json');rows=[]
assert len(s['attempts'])==3 and s['owned_processes_exited']
for a in s['attempts']:
 case=R/a['case'];q=read(O/f'local_review_r{a["index"]}.json');result=read(case/'result.json');runtime=read(case/'actual_runtime_validation.json');lease=read(case/'native_lease_validation.json')
 assert q['passed'] and q['result_sha256']==sha(case/'result.json') and runtime['passed'] and lease['passed']
 assert read(case/'depth_continuity_validation.json')['passed'] and read(case/'visual_source_validation.json')['passed']
 assert read(case.parents[1]/'metal_material_source_audit.json')['passed']
 assert result['policy_revision']=='rgbd-v4-target-centered-dev-v36' and lease['commands_filtered']==0
 rows.append(dict(index=a['index'],case=a['case'],physical_gap_m=q['physical_gap_m'],front_angle_deg=q['original_front_yaw_error_deg'],sim_seconds=result['sim_seconds'],frames=result['frames'],SAM=result['semantic_calls'],depth_witnesses=read(case/'depth_continuity_validation.json')['witness_count'],camera_requests=read(case/'visual_source_validation.json')['delivered_camera_requests'],contacts=len(result['contacts']),all_nonzero_certificates=sum(lease['nonzero_commands_by_stage'].values()),frozen_source_manifest_sha256=sha(case.parents[1]/'frozen_source_sha256.json')))
assert len({r['frozen_source_manifest_sha256'] for r in rows})==1
v=dict(passed=True,scope='Three original case03 runs at same frozen configuration; not three distinct cases or broad stability',runs=rows,original_case03=True,default_v17_unchanged=True,real_time_accepted=False,hardware_accepted=False,admit_original_continuous_case12=True)
(O/'local_stability_validation.json').write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');print(json.dumps(v))
