import json,hashlib
from pathlib import Path
O=Path(__file__).resolve().parent;R=O.parents[2];C=R/'depth_method/candidates/rgbd-v4-target-centered-v33';CASE=R/'classroom_scene/evaluations/kitchen20_sim62_sink03_v33_local_20261118_r1/runs/kitchen20_03'
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
source=read(C/'source_sha256.json');protected=read(O/'protected_before.json')
assert all(sha(C/'source'/n)==h for n,h in source.items());assert all(sha(R/n)==h for n,h in protected.items())
a=read(CASE/'actual_runtime_validation.json');n=read(CASE/'native_lease_validation.json');b=read(O/'browser_validation.json');s=read(O/'local_suite_status.json')
assert a['passed'] and n['passed'] and b['passed'] and sha(O/'index.html')==b['html_sha256'] and s['owned_processes_exited']
v=dict(component_complete=True,ongoing_goal_complete=False,controller_arrived=True,independent_parking_quality_passed=False,physical_gap_m=.2181795717777153,physical_front_angle_deg=8.056384737599933,quality_front_limit_deg=5.,repetitions_launched=1,continued_to_case12=False,new_actual_navigation=1,new_navigation_SAM_calls=156,protected_parent_files_checked=len(protected),frozen_source_files_checked=len(source),complete_engineering=2620,archived_frames=777,causal_map_frames=n['source_frames'],all_nonzero_commands=sum(n['nonzero_commands_by_stage'].values()),all_native_early_brakes_replayed=True,commands_filtered=0,media_fps=5,media_resolution=[960,360],directly_embedded_complete_actual_video=True,offline_desktop_mobile_browser_passed=True,html_sha256=sha(O/'index.html'),owned_services_exited=True,prior_failures_and_sources_preserved=True,next_revision='v34')
(O/'component_delivery_receipt.json').write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');print(json.dumps(v))
