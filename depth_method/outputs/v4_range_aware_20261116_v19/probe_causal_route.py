"""Unexecuted route/action probes on two independently recorded causal states."""
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
from PIL import Image

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
CANDIDATE=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v19'
CASE=ROOT/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v18_20261116_v1/runs/kitchen20_12'
sys.path[:0]=[str(CANDIDATE/'source/depth_method'),str(CANDIDATE/'source/our_method')]
from replay_sink_refresh import LoggedGraph,read,sha,plain
from femto_dev.navigation import NativeFrame
from rgbd_v4.range_aware_policy import RangeAwareViewPolicy
from rgbd_v4.view_refresh_policy import ViewReverseChecker
from rgbd_v4.view_refresh_track import ViewRegionTrack
from rgbd_v4.dual_map import DualRayMap
from rgbd_v3.transit_clearance import margin
from rgbd_v3.transit_following import speed_cap


def main():
    config=read(CASE/'derived_config.json')
    nav=config['development']['stage2_navigation']
    nav['revision']=nav['implementation_revision']=nav['v4']['revision']='rgbd-v4-target-centered-dev-v19'
    graph=LoggedGraph();graph.correction_revision=0
    p=RangeAwareViewPolicy(config,'board')
    p.odometry=graph;p.grid=DualRayMap(config,graph)
    p.checker=ViewReverseChecker(p.grid,p.settings['depth_v2'])
    p.target=ViewRegionTrack(config,'board',p.adapter,graph)
    inputs={};integrated=0;results=[]
    try:
        for row in map(json.loads,(CASE/'decisions.jsonl').open()):
            seq=row['sequence'] if 'sequence' in row else integrated
            if seq>595:break
            stamp=row['observation_time_s'];pose=np.asarray(row['estimated_pose_se2'])
            graph.update(row['slam']);graph.correction_revision=row['slam']['correction_revision']
            rgbp=CASE/'rgb'/f'{seq:06d}.png';depthp=CASE/'depth_f32'/f'{seq:06d}.npy'
            for path in (rgbp,depthp):inputs[str(path.relative_to(ROOT))]=sha(path)
            frame=NativeFrame(np.asarray(Image.open(rgbp).convert('RGB')),np.load(depthp),stamp,stamp,stamp,seq)
            assert row['tracking']['tracked']
            p.grid.focus_tiles={tuple(t) for t in row['map'].get('focus_tiles_at_integration',[])}
            p.grid.integrate(p.adapter.aligned_depth_grid(frame),pose);integrated+=1
            receipt=CASE/'inference'/f'{seq:06d}.receipt.json'
            if receipt.exists():
                responsep=CASE/'inference'/f'{seq:06d}.response.npz';data=read(receipt)
                for path in (receipt,responsep):inputs[str(path.relative_to(ROOT))]=sha(path)
                with np.load(responsep) as response:
                    detections=[dict(mask=m.copy(),score=float(s)) for m,s in zip(response['masks'],response['scores'])]
                source=SimpleNamespace(frame=frame,anchor=graph.anchor_id,odom_pose=pose,category='board',task_epoch=p.epoch)
                p.bearing_guide.observe(source,detections)
                p.atlas.observe(source,data['relevance_scores'])
                p.target.update_native(frame,pose,detections)
            if seq not in (195,595):continue
            p.stage=2;p.phase='transit';p.current_applied=np.asarray(row['receiver_applied_vw'])
            p.transit_path=None;p.transit_role=None;p._signed_path=None;p._reverse_route=False
            p.checker.anchor=np.asarray(row['prior_anchor_se2']) if row['prior_anchor_se2'] is not None else None
            p.checker.startup_rotation=False
            graph.navigation_pivot_diagnostic=row['v4']['pivot_reference']
            override=p._observe_current_view(frame,pose,bool(np.max(abs(p.current_applied))<=.005))
            current_clear=bool(p._refresh_circle().clear(pose))
            bearing_selected=p._select_bearing_observation(frame,pose) if current_clear else False
            selected=bearing_selected or (p._select_exploration(frame,pose) if current_clear else False)
            command=None;certificate=False;pivot_wait=None
            if selected:
                speed=speed_cap(margin(p._refresh_circle(),pose),p.v3['exploration_speed_m_s'],p.v3['clearance_following'])
                command,done=p._transit_command(pose,p.transit_path,speed,endpoint_tolerance=.04,lookahead=.2)
                pivot_wait=p._waiting_for_pivot_reference(command)
                certificate=p._gate(pose,command)
            result=dict(nonzero_certified_action=bool(override is None and selected and command is not None and command.any() and certificate and not pivot_wait),
                scope='Unexecuted first-action probe on the map reconstructed only through this original timestamp.',
                limitations='Does not propagate an alternative action into later frames or prove task completion; no new localization run.',
                navigation_runs=0,model_calls=0,ground_truth_used=False,future_frames_used=False,
                integrated_frames=integrated,sequence=seq,time_s=stamp,recorded_status=row['status'],
                new_observation_override=override is not None,metric_target_committed=p.target.fix is not None,
                current_circle_clear=current_clear,bearing_route_selected=bool(bearing_selected),
                fallback_exploration_selected=bool(selected and not bearing_selected),
                route=p.transit_path,route_role=p.transit_role,
                command_vw=command,all_native_early_brakes_and_circle_check=bool(certificate),
                pivot_reference_wait=pivot_wait,checker_reason=p.checker.last_reason,
                bearing_selection=p.bearing_selection_diagnostic,
                decisions_sha256=sha(CASE/'decisions.jsonl'))
            results.append(result)
            print(json.dumps({k:v for k,v in result.items() if k not in ('bearing_selection','route')},default=plain),flush=True)
        summary=dict(navigation_runs=0,model_calls=0,ground_truth_used=False,future_frames_used=False,
            scope='Two independent archived-state component probes, not a simulated v19 trajectory.',
            recorded_setup_certificate_preserved=True,recorded_evidence_flags_preserved=True,
            observation_override_removed=all(not r['new_observation_override'] for r in results),
            certified_nonzero_probes=sum(r['nonzero_certified_action'] for r in results),
            blocked_map_probes=sum(not r['current_circle_clear'] for r in results),
            inputs_sha256=inputs,probes=results)
        (OUT/'causal_route_probes.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,default=plain)+'\n')
        assert len(results)==2 and summary['observation_override_removed']
    finally:p.shutdown()


if __name__=='__main__':main()
