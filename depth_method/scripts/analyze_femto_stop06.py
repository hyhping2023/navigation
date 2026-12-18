"""Post-execution, causal-mm diagnostics for workarea 06; no policy changes."""
from pathlib import Path
import json,sys,math
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
CASE=ROOT/'depth_method/outputs/femto_full36_native_20261029_v1/workarea_random_cold_start_06'
OUT=ROOT/'depth_method/outputs/femto_docking_goal_audit_20261030_v1'
sys.path[:0]=[str(CASE/'source_snapshot/depth_method'),str(CASE/'source_snapshot/our_method')]
from femto_dev.navigation import NativeFrame,NativeAdapter,RotationReservationChecker
from femto_dev.three_stage import StaticVisibilityMap,BodySweep3D,inside_boxes
from rgbdnav.planning import advance,wrap
from rgbnav.motion_lease import leased_motion_safe


def missing_shell(g,q):
    r=g.resolution;hz=g.z_resolution/2;margin=g.config['robot']['obstacle_margin_m']
    boxes=g.config['robot']['collision_boxes_base'];cs,sn=math.cos(q[2]),math.sin(q[2]);rot=np.array([[cs,-sn],[sn,cs]])
    a,b=math.cos(g.current_pose[2]),math.sin(g.current_pose[2]);cr=np.array([[a,-b],[b,a]])
    parts=[];whole=True
    for box in boxes:
        center=np.asarray(box['center']);h=np.asarray(box['size'])/2+margin
        corners=(center[:2]+np.array([[-1,-1],[-1,1],[1,-1],[1,1]])*h[:2])@rot.T+q[:2]
        whole &= bool((np.linalg.norm(corners,axis=1)<=.5).all())
        lo,hi=g.cells(corners.min(0)),g.cells(corners.max(0))
        x,y=np.meshgrid(np.arange(lo[0],hi[0]+1),np.arange(lo[1],hi[1]+1),indexing='ij')
        cells=np.column_stack((x.ravel(),y.ravel()));local=(g.xy(cells)-q[:2])@rot
        cells=cells[(np.abs(local-center[:2])<=h[:2]+r/2*(abs(cs)+abs(sn))).all(1)]
        zi=np.flatnonzero(abs(g.z-center[2])<=h[2]+hz)
        parts.append(np.column_stack((np.repeat(cells,len(zi),axis=0),np.tile(zi,len(cells)))))
    ijk=np.unique(np.concatenate(parts),axis=0);xyz=np.column_stack((g.xy(ijk[:,:2]),g.z[ijk[:,2]]))
    own=xyz.copy();own[:,:2]=(xyz[:,:2]-g.current_pose[:2])@cr
    own=inside_boxes(own,boxes,whole_half=[r/2*(abs(a)+abs(b))]*2+[hz])
    prior=np.linalg.norm(xyz[:,:2],axis=1)+r/math.sqrt(2)<=.5
    if whole:prior[:]=True
    missing=~(g.free_voxels()[tuple(ijk.T)]|own|prior)
    occupied=int(g.occupied[tuple(ijk.T)].sum());coarse=ijk[missing]
    offsets=np.array([[i,j,k]for i in range(4)for j in range(4)for k in range(2)])
    keys=(coarse[:,None,:]*[4,4,2]+offsets).reshape(-1,3);fxy=r/4;fz=g.z_resolution/2
    fine=np.column_stack((g.origin+(keys[:,:2]+.5)*fxy,g.p['z_min_m']+(keys[:,2]+.5)*fz))
    local=fine.copy();local[:,:2]=(fine[:,:2]-q[:2])@rot
    intersects=inside_boxes(local,boxes,padding=margin,whole_half=[-fxy/2*(abs(cs)+abs(sn))]*2+[-fz/2])
    keys=keys[intersects];fine=fine[intersects]
    own=fine.copy();own[:,:2]=(fine[:,:2]-g.current_pose[:2])@cr
    own=inside_boxes(own,boxes,whole_half=[fxy/2*(abs(a)+abs(b))]*2+[fz/2])
    prior=np.linalg.norm(fine[:,:2],axis=1)+fxy/math.sqrt(2)<=.5
    pending=~(own|prior);fine=fine[pending];keys=keys[pending]
    proven=g.fine_certified(keys,fine)if len(keys)else np.zeros(0,bool)
    bad=fine[~proven];local=bad.copy();local[:,:2]=(bad[:,:2]-g.current_pose[:2])@cr
    return dict(occupied_voxels=occupied,coarse_missing=len(coarse),fine_pending=len(fine),fine_missing=len(bad),
        missing_height_range_m=[float(bad[:,2].min()),float(bad[:,2].max())]if len(bad)else None,
        missing_body_local_xy_range_m=[local[:,:2].min(0).tolist(),local[:,:2].max(0).tolist()]if len(bad)else None,
        missing_by_height=dict(low_below_0p25=int((bad[:,2]<.25).sum()),middle_0p25_to_0p8=int(((bad[:,2]>=.25)&(bad[:,2]<.8)).sum()),upper_at_least_0p8=int((bad[:,2]>=.8).sum())),
        examples_map_xyz_m=bad[:20].tolist())


def main():
    c=json.loads((CASE/'derived_config.json').read_text());g=StaticVisibilityMap(c);checker=BodySweep3D(g)
    adapter=NativeAdapter(c);rgb=np.zeros((720,1280,3),np.uint8)
    ds=[json.loads(s)for s in(CASE/'decisions.jsonl').read_text().splitlines()];states=np.load(CASE/'states_eval_only.npy')
    rotation=None;focus=[];commands_checked=0;rejected=[]
    for i,d in enumerate(ds):
        t=d['observation_time_s'];pose=np.asarray(d['estimated_pose_se2']);command=np.asarray(d['command_vw'])
        checker.anchor=np.asarray(d['prior_anchor_se2'])if d['prior_anchor_se2']is not None else None
        if rotation is None:rotation=RotationReservationChecker(checker,pose,c['development']['startup'])
        if d['tracking']['tracked']:
            z=np.asarray(Image.open(CASE/'depth_mm'/f'{i:06d}.png'),np.float32)/1000;z[z==0]=np.nan
            g.integrate(adapter.aligned_depth_grid(NativeFrame(rgb,z,t,t,t,i)),pose)
        prior=np.flatnonzero(states[:,0]<t-1e-7);applied=states[prior[-1],5:7]if len(prior)else np.zeros(2)
        if np.any(command):
            commands_checked+=1
            if not leased_motion_safe(rotation if d['stage']==1 else checker,pose,applied,command):rejected.append(i)
        if i not in [290,317,397]:continue
        goal=np.asarray(d['measured_goal_se2']);bearing=math.atan2(goal[1]-pose[1],goal[0]-pose[0]);error=wrap(bearing-pose[2])
        rate=0 if abs(error)<.015 else float(np.clip(error*1.5,-.3,.3));candidates=[]
        for speed in [.12,.06,.015]:
            cmd=np.array([speed,rate]);n=max(2,int(math.ceil(speed*.4/(g.resolution*.4)))+1,int(math.ceil(abs(rate)*.4/.03))+1)
            poses=[advance(pose,cmd,s)for s in np.linspace(0,.4,n)];fresh=BodySweep3D(g);fresh.anchor=checker.anchor
            mask=fresh.batch_poses(poses);first=int(np.flatnonzero(~mask)[0])if not mask.all()else None
            q=poses[first]if first is not None else None
            candidates.append(dict(speed_m_s=speed,turn_rad_s=rate,horizon_s=.4,certified=bool(mask.all()),
                first_rejected_time_s=float(np.linspace(0,.4,n)[first])if first is not None else None,
                first_rejected_pose=q.tolist()if q is not None else None,
                missing_shell=missing_shell(g,q)if q is not None else None))
        focus.append(dict(sequence=i,time_s=t,recorded_status=d['status'],recorded_reason=d['checker_reason'],
            path_bearing_error_deg=math.degrees(error),estimated_remaining_goal_m=float(np.linalg.norm(goal[:2]-pose[:2])),
            current_pose=pose.tolist(),candidates=candidates))
        print(json.dumps(dict(sequence=i,time_s=t,candidates=candidates)),flush=True)
    receipt=dict(scope='causal_archived_mm_depth_diagnostic; no_new_simulation_or_policy_change',
        exact_live_float_depth_unavailable=True,recorded_executed_commands_checked=commands_checked,
        rejected_recorded_commands=rejected,case=CASE.name,
        actual_endpoint_displacement_m=float(np.linalg.norm(states[-1,1:3]-states[0,1:3])),focus=focus)
    (OUT/'workarea06_stop_analysis.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':main()
