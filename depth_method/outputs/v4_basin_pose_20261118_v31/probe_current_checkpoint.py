"""Counterfactual pose selection on actual v30 checkpoint inputs, never motion."""
import hashlib,json,sys,math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
C=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v31'
CASE=ROOT/'classroom_scene/evaluations/kitchen20_sim62_sink03_v30_local_20261118_r1/runs/kitchen20_03'
sys.path[:0]=[str(C/'source/depth_method'),str(C/'source/our_method')]
from femto_dev.navigation import NativeFrame
from femto_dev.stage2_slam import compose,inverse,relative
from rgbd_v4.basin_pose_policy import BasinPosePolicy
from rgbd_v4.associated_surface import SurfaceMeasurement
from rgbd_v3.geometry import CircleMap
from rgbd_v3.transit_clearance import ReservedRoutes,translation_cover
from rgbd_v4.route_memory import route_proof

class LoggedGraph:
    def update(self,row):
        d=row['slam'];self.correction_revision=d['correction_revision'];self.map_from_odom=np.asarray(d['map_from_odom'])
        self.maps=np.asarray(d['keyframe_map_poses']).reshape(-1,3);self.odoms=np.asarray(d['keyframe_odom_poses']).reshape(-1,3)
        self.anchor_id=max(0,len(self.maps)-1)
    def source_pose(self,a,p):return compose(inverse(self.map_from_odom),compose(self.maps[a],relative(self.odoms[a],p)))

def plain(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    raise TypeError(type(v).__name__)

def main():
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    raw=(CASE/'decisions.jsonl').read_text().splitlines();rows={s:json.loads(raw[s]) for s in [460,465]}
    cfg=json.loads((CASE/'derived_config.json').read_text().replace('dev-v30','dev-v31'))
    p=BasinPosePolicy(cfg,'sink');graph=LoggedGraph();p.odometry=graph
    try:
        graph.update(rows[460]);frame=NativeFrame(np.array(Image.open(CASE/'rgb/000460.png').convert('RGB')),
            np.load(CASE/'depth_f32/000460.npy'),46.,46.,46.,460)
        with np.load(CASE/'inference/000460.response.npz') as z:ds=[dict(mask=m,score=float(s)) for m,s in zip(z['masks'],z['scores'])]
        measurement=SurfaceMeasurement(cfg,'sink',p.adapter,graph)
        assert measurement.update_native(frame,np.asarray(rows[460]['estimated_pose_se2']),ds)
        p.target=SimpleNamespace(surface_source=measurement.surface_source,p=p.target.p,center=measurement.center)
        graph.update(rows[465]);pose=np.asarray(rows[465]['estimated_pose_se2'])
        current=SimpleNamespace(time_s=46.5,sequence=465)
        p._observe_basin_orientation(current,pose)
        with np.load(CASE/'maps/000465.npz') as z:
            circle=CircleMap(z['single_free'],z['single_occupied'],z['origin'],float(z['resolution']),
                float(z['v3_circle_radius_m']),prior=(z['prior_anchor'],.5))
        reserve=p.v3['transit_tracking_reserve_m']+translation_cover(cfg['execution']['control_hz'],p.v3['transit_speed_m_s'],p.v3['exploration_speed_m_s'])
        routes=ReservedRoutes(circle,reserve);p._planning_circle=lambda:routes
        selected=p._select_dock(current,pose);path=p.transit_path if selected else None
        output=dict(scope='Actual v30 causal inputs; new v31 candidate pose was NOT executed',
            navigation_runs=0,model_calls=0,selected=selected,route_proof=bool(selected and route_proof(routes,path)),
            normal_source=p.basin_orientation_source,target_center=measurement.center(),estimated_pose=pose,
            selected_path=path,staging_candidates=p.staging_candidates_diagnostic,events=p.transfer_events,
            map_sequence=465,source_sequence=460,old_later_frames_are_not_new_actions=True,GT_policy_input=False,
            source_hashes={str((CASE/n).relative_to(ROOT)):sha(CASE/n) for n in ['rgb/000460.png','depth_f32/000460.npy','inference/000460.response.npz','maps/000465.npz']},
            decision_rows_sha256={s:hashlib.sha256(raw[s].encode()).hexdigest() for s in rows})
        # Geometry evaluation follows selection; these native poses are not planner input.
        cameras={r['sequence']:r for r in map(json.loads,(CASE/'camera_states_eval_only.jsonl').open()) if r['sequence']==460}
        base=np.asarray(cameras[460]['bodies']['/World/L1Air/DemoPhysics/Base'])
        true_yaw=math.atan2(base[0,1],base[0,0])
        relative_yaw=p.basin_orientation_source['yaw'] if p.basin_orientation_source else None
        output['posthoc_surface_yaw_error_deg']=(None if relative_yaw is None else math.degrees(math.remainder(true_yaw+relative_yaw,2*math.pi)))
        (OUT/'current_checkpoint_pose_probe.json').write_text(json.dumps(output,default=plain,indent=2)+'\n')
        print(json.dumps({k:output[k] for k in ['selected','route_proof','normal_source','posthoc_surface_yaw_error_deg']},default=plain))
    finally:p.shutdown()

if __name__=='__main__':main()
