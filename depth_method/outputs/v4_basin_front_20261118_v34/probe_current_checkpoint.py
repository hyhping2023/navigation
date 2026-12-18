import importlib.util,json,sys,numpy as np
from pathlib import Path
from types import SimpleNamespace
from PIL import Image
O=Path(__file__).resolve().parent;R=O.parents[2];C=R/'depth_method/candidates/rgbd-v4-target-centered-v34'
sys.path[:0]=[str(C/'source/depth_method'),str(C/'source/our_method')]
from femto_dev.stage2_slam import compose,inverse,relative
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

from rgbd_v4.basin_front_policy import BasinFrontReferencePolicy
from rgbd_v4.associated_surface import SurfaceMeasurement
from femto_dev.navigation import NativeFrame
from rgbd_v3.geometry import CircleMap
from rgbd_v3.transit_clearance import ReservedRoutes,translation_cover
from rgbd_v4.route_memory import route_proof
CASE=R/'classroom_scene/evaluations/kitchen20_sim62_sink03_v33_local_20261118_r1/runs/kitchen20_03'
rows={i:r for i,r in enumerate(map(json.loads,(CASE/'decisions.jsonl').open())) if i in [460,465]}
cfg=json.loads((CASE/'derived_config.json').read_text().replace('dev-v33','dev-v34'));p=BasinFrontReferencePolicy(cfg,'sink');graph=LoggedGraph();p.odometry=graph;p.target.odometry=graph
try:
 graph.update(rows[460]);pose=np.asarray(rows[460]['estimated_pose_se2']);frame=NativeFrame(np.array(Image.open(CASE/'rgb/000460.png').convert('RGB')),np.load(CASE/'depth_f32/000460.npy'),46.,46.,46.,460)
 with np.load(CASE/'inference/000460.response.npz') as z:ds=[dict(mask=m,score=float(s)) for m,s in zip(z['masks'],z['scores'])]
 measurement=SurfaceMeasurement(cfg,'sink',p.adapter,graph);assert measurement.update_native(frame,pose,ds)
 p.target.update_native(frame,pose,ds);p.target.surface_source=measurement.surface_source
 before=p.target.aim_source['point'].copy();assert p.target.whole_mask_surface is not None
 graph.update(rows[465]);pose=np.asarray(rows[465]['estimated_pose_se2']);current=SimpleNamespace(time_s=46.5,sequence=465)
 p._observe_basin_orientation(current,pose);assert p.target.front_reference is not None
 with np.load(CASE/'maps/000465.npz') as z:circle=CircleMap(z['single_free'],z['single_occupied'],z['origin'],float(z['resolution']),float(z['v3_circle_radius_m']),prior=(z['prior_anchor'],.5))
 reserve=p.v3['transit_tracking_reserve_m']+translation_cover(cfg['execution']['control_hz'],p.v3['transit_speed_m_s'],p.v3['exploration_speed_m_s']);routes=ReservedRoutes(circle,reserve);p._planning_circle=lambda:routes
 selected=p._select_dock(current,pose)
 output=dict(scope='Actual v33 old observation and causal map only; v34 plan not executed',model_calls=0,navigation_runs=0,reference=p.target.diagnostics()['front_reference'],raw_point=before,selected=selected,route_proof=bool(selected and route_proof(routes,p.transit_path)),path=p.transit_path,candidates=p.staging_candidates_diagnostic,events=p.transfer_events,GT_policy_input=False)
 (O/'current_checkpoint_probe.json').write_text(json.dumps(output,default=plain,indent=2)+'\n');print(json.dumps({k:output[k] for k in ['selected','route_proof','reference']},default=plain))
finally:p.shutdown()
