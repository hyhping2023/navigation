"""Independent component probes on original causal maps; no alternative trajectory."""
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import numpy as np
from PIL import Image

OUT=Path(__file__).resolve().parent; ROOT=OUT.parents[2]
CANDIDATE=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v20'
CASE=ROOT/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v19_20261116_v1/runs/kitchen20_12'
sys.path[:0]=[str(CANDIDATE/'source/depth_method'),str(CANDIDATE/'source/our_method')]
from femto_dev.navigation import NativeFrame
from femto_dev.stage2_slam import compose,inverse,relative
from rgbd_v4.edge_recovery_policy import EdgeRecoveryPolicy
from rgbd_v4.surface_edge import StoppedEdge, SurfaceEdgeReference
from rgbd_v4.dual_map import DualRayMap
from rgbd_v4.view_refresh_policy import ViewReverseChecker

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def plain(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    raise TypeError(type(v).__name__)

class LoggedGraph:
    def update(self,row):
        data=row['slam']; self.correction_revision=data['correction_revision']
        self.map_from_odom=np.asarray(data['map_from_odom'])
        self.maps=np.asarray(data['keyframe_map_poses']).reshape(-1,3)
        self.odoms=np.asarray(data['keyframe_odom_poses']).reshape(-1,3)
        self.anchor_id=max(0,len(self.maps)-1)
        self.navigation_pivot_diagnostic=row['v4']['pivot_reference']
        self.stationary_rotation=bool(self.navigation_pivot_diagnostic.get('enabled'))
        self.translation_handover_diagnostic=data.get('v4_translation_handover',{})
    def source_pose(self,anchor,pose):
        return compose(inverse(self.map_from_odom),compose(self.maps[anchor],relative(self.odoms[anchor],pose)))
    def translation_handover_ready(self,frame):
        # No synthetic success for a handover not requested by the recorded run.
        return self.translation_handover_diagnostic.get('ready',False)


def main():
    started=time.monotonic(); config=read(CASE/'derived_config.json')
    nav=config['development']['stage2_navigation']
    nav['revision']=nav['implementation_revision']=nav['v4']['revision']='rgbd-v4-target-centered-dev-v20'
    p=EdgeRecoveryPolicy(config,'board'); graph=LoggedGraph()
    p.odometry=graph;p.grid=DualRayMap(config,graph)
    p.checker=ViewReverseChecker(p.grid,p.settings['depth_v2'])
    p.local_edge=StoppedEdge(config,p.adapter,graph)
    rows=[json.loads(line) for line in (CASE/'decisions.jsonl').open()]
    inputs={str(CASE.relative_to(ROOT))+'/decisions.jsonl':sha(CASE/'decisions.jsonl')}
    edge_samples=[];arrival=None;retreat=None;frame_count=0
    try:
        for seq,row in enumerate(rows):
            if seq>1065:break
            graph.update(row);pose=np.asarray(row['estimated_pose_se2']);stamp=row['observation_time_s']
            rgbp=CASE/'rgb'/f'{seq:06d}.png';depthp=CASE/'depth_f32'/f'{seq:06d}.npy'
            inputs[str(rgbp.relative_to(ROOT))]=sha(rgbp);inputs[str(depthp.relative_to(ROOT))]=sha(depthp)
            f=NativeFrame(np.asarray(Image.open(rgbp).convert('RGB')),np.load(depthp),stamp,stamp,stamp,seq)
            p.grid.focus_tiles={tuple(t) for t in row['map'].get('focus_tiles_at_integration',[])}
            p.grid.integrate(p.adapter.aligned_depth_grid(f),pose);frame_count+=1
            p.checker.anchor=np.asarray(row['prior_anchor_se2']) if row['prior_anchor_se2'] is not None else None
            p.checker.startup_rotation=False
            if seq in (571,574,780,785,790,792):
                target=row['v4']['live_target']['center_world']
                ref=SurfaceEdgeReference(config,p.adapter,graph);ref.update(f,pose,target)
                edge_samples.append(dict(sequence=seq,time_s=stamp,
                    old_yaw_error_rad=row['v4']['workarea_edge']['yaw_error_rad'],
                    new_measurement=ref.diagnostics(pose,stamp)))
            if 780<=seq<=792:
                p.local_edge.observe(f,pose,row['v4']['live_target']['center_world'],
                                     bool(np.max(np.abs(row['receiver_applied_vw']))<=.005))
            if seq==792:
                p.stage=3;p.phase='entry_turn';p.current_applied=np.asarray(row['receiver_applied_vw'])
                p._local_stamp=stamp
                live=dict(row['v4']['live_target'])
                p.target=SimpleNamespace(region=dict(),fix=dict(sequence=live['source_sequence'],time_s=live['source_time_s']),
                    local_reference=live['local_reference'],live=lambda pose,stamp:dict(live))
                command=p._align(f,pose,True)
                arrival=dict(sequence=seq,time_s=stamp,recorded_status=row['status'],
                    candidate_status=p.status,arrived=p.terminal,arrival=p.arrival_result,
                    local_pair=p.local_edge.last,edge=p.edge_diagnostic,command_vw=command,
                    native_body_and_circle_and_all_early_brakes=p._gate(pose,command),
                    input_scope='Original logged target identity/center and estimated pose; current saved depth for edge/gap.',
                    no_action_executed=True)
                assert not p.terminal and not p.arrival_result['eligible']
                assert command[0]==0 and command[1]>0
                assert arrival['native_body_and_circle_and_all_early_brakes']
                print(json.dumps(dict(arrival_probe=arrival),default=plain),flush=True)
            if seq==1065:
                p.stage=2;p.phase='transit';p.current_applied=np.asarray(row['receiver_applied_vw'])
                p.recovery.reset();p._cancel_body_recovery();p.reobserve=None
                clear=p._refresh_circle().clear(pose)
                selected=p._select_body_recovery(f,pose)
                command=np.array([(p._body_recovery['direction'] if selected else -1)*p.v4['local_speed_m_s'],0.])
                certificate=bool(selected and p._gate(pose,command))
                path=None if not selected else p.transit_path.copy()
                issued=p._follow_body_recovery(f,pose,True) if selected else np.zeros(2)
                retreat=dict(sequence=seq,time_s=stamp,current_circle_clear=clear,
                    selected=selected,path=path,geometric_candidate_command_vw=command,
                    native_full_body_and_all_early_brakes=certificate,
                    candidate_returned_command_vw=issued,candidate_status=p.status,
                    localization_handover_record=graph.translation_handover_diagnostic,
                    attempts=p.recovery.attempts,diagnostic=p.transit_clearance_diagnostic,
                    no_action_executed=True)
                print(json.dumps(dict(retreat_probe=retreat),default=plain),flush=True)
            if seq%200==0:print(json.dumps(dict(causal_frames=frame_count,elapsed_s=time.monotonic()-started)),flush=True)
        recovery=[r for r in rows if r['status']=='v4_bounded_reobserve']
        result=dict(passed=bool(retreat['selected'] and retreat['native_full_body_and_all_early_brakes']),scope='Independent recorded-state component probes, not a new trajectory or navigation success.',
            navigation_runs=0,model_calls=0,future_frames_used=False,GT_policy_input=False,
            original_derived_certificate_and_evidence_settings_preserved=True,
            source_frames=frame_count,source_manifest_sha256=sha(CANDIDATE/'source_sha256.json'),
            original_recovery_frames=len(recovery),original_nonzero_recovery_commands=sum(np.any(r['command_vw']) for r in recovery),
            edge_samples=edge_samples,arrival_probe=arrival,retreat_probe=retreat,inputs_sha256=inputs,
            limitations='Original recorded target/poses are fixed probe inputs. Localization is not rerun; an unrequested handover is not assumed ready. Later original frames are never used as consequences of candidate commands.',
            elapsed_s=time.monotonic()-started)
        (OUT/'failure_replay.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,default=plain)+'\n')
        assert result['passed'],retreat
    finally:p.shutdown()

if __name__=='__main__':main()
