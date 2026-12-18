from copy import deepcopy
import math
import numpy as np
import pytest
from femto_dev.three_stage import load_three_stage,StaticVisibilityMap,BodySweep3D,robust_planar_fit,ray_plane_feature_depth,measured_box_proof,ThreeStagePolicy
from types import SimpleNamespace
from femto_dev.navigation import NativeAdapter,NativeTargetTracker
from femto_dev.three_stage import AssociatedTargetTracker
from femto_dev.three_stage import fit_depth_se2_clouds
from rgbnav.motion_lease import leased_motion_safe
from rgbdnav.contracts import RGBDFrame,base_from_optical,transform


@pytest.fixture
def grid():
    c=load_three_stage();c['mapping']['extent_m']=3.;return StaticVisibilityMap(c)


def test_clear_start_is_separate_from_free_map_and_does_not_move(grid):
    check=BodySweep3D(grid);check.anchor=np.zeros(3)
    assert check.batch_poses([[0,0,0],[.03,0,0]]).all()
    assert check.batch_poses([[0,0,yaw] for yaw in np.linspace(0,2*math.pi,181)]).all()
    assert not check.batch_poses([[.7,0,0]])[0]
    assert not np.isfinite(grid.free_at).any()
    assert leased_motion_safe(check,np.zeros(3),[0,0],[.05,0])
    assert np.allclose(check.anchor,0)


def test_measured_obstacle_vetoes_cleared_start(grid):
    check=BodySweep3D(grid);check.anchor=np.zeros(3)
    cell=grid.cells([.25,0]);grid.occupied[cell[0],cell[1],2]=True
    assert not check.batch_poses([[0,0,0]])[0]


def test_unknown_body_gap_is_not_current_self_volume(grid):
    grid.time=0.;grid.free_at[:]=0.
    cell=grid.cells([.2,0]);zi=np.argmin(abs(grid.z-.5));grid.free_at[cell[0],cell[1],zi]=-np.inf
    check=BodySweep3D(grid)
    assert check.batch_poses([[0,0,0]])[0]
    assert not check.batch_poses([[.1,0,0]])[0]


def test_static_memory_needs_repeated_observation_age_and_pose_quality(grid):
    grid.time=10.;grid.free_at[:]=0.;grid.seen[:]=1
    assert not grid.free_voxels().any()
    grid.seen[:]=2
    assert grid.free_voxels().all()
    grid.pose_budget=.03
    assert not grid.free_voxels().any()
    grid.pose_budget=0.;grid.time=31.
    assert not grid.free_voxels().any()


def test_structural_memory_does_not_erase_a_later_obstacle(grid):
    grid.time=10.;grid.free_at[:]=0.;grid.seen[:]=3;grid.occupied[10,10,5]=True
    assert not grid.free_voxels()[10,10,5]


def test_external_return_in_bbox_gap_is_not_filtered_as_robot(grid):
    point=np.array([[.26,0,.5]])
    camera=transform(point,np.linalg.inv(base_from_optical(grid.camera)))[0]
    k=np.asarray(grid.camera['K']);u=int(round(k[0,0]*camera[0]/camera[2]+k[0,2]-.5));v=int(round(k[1,1]*camera[1]/camera[2]+k[1,2]-.5))
    depth=np.full((512,512),np.nan,np.float32);depth[v-2:v+3,u-2:u+3]=camera[2]
    frame=RGBDFrame(np.zeros((512,512,3),np.uint8),depth,0.,0.,0.,0)
    grid.integrate(frame,np.zeros(3))
    cell=grid.cells(point[0,:2]);assert grid.occupied[cell[0],cell[1]].any()


def test_planar_fit_uses_measured_correspondences_and_rejects_unrelated_points():
    rng=np.random.default_rng(1);old=rng.uniform([.3,-1,.1],[3,1,1.1],(100,3));angle=-.04
    rot=np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
    new=old.copy();new[:,:2]=old[:,:2]@rot.T+[.01,-.005];new+=rng.normal(0,.001,new.shape);new[:20]=rng.uniform(-1,1,(20,3))
    fit=robust_planar_fit(old,new)
    assert fit is not None and np.max(abs(fit[0]-rot))<.003 and np.max(abs(fit[1]-[.01,-.005]))<.003
    assert robust_planar_fit(old,rng.uniform(-1,1,old.shape)) is None


def test_localization_depth_is_intersection_with_measured_plane_not_median_range():
    neighbours=np.array([[[-.1,-.1,1.8],[.1,-.1,1.8],[-.1,.1,2.2],[.1,.1,2.2]]])
    ray=np.array([[.02,.03,1.]])
    points,good=ray_plane_feature_depth(neighbours,ray)
    assert good[0] and abs(points[0,2]-2/(1-2*.03))<1e-8
    neighbours[0,3,2]+=.5
    assert not ray_plane_feature_depth(neighbours,ray)[1][0]


def test_fine_volume_proof_requires_real_archived_depth_from_two_frames(grid):
    camera=base_from_optical(grid.camera);point=transform(np.array([[0.,0.,.8]]),camera)
    grid.time=1.;key=np.array([[100,100,10]])
    depth=np.full((512,512),2.,np.float32)
    grid.archive=[(0.,0.,0,np.linalg.inv(camera),depth)]
    assert not grid.fine_certified(key,point)[0]
    grid.revision+=1;grid.archive.append((.5,0.,1,np.linalg.inv(camera),depth))
    assert grid.fine_certified(key,point)[0]
    assert not np.isfinite(grid.free_at).any()


def test_exact_projection_excludes_only_pixels_outside_box_and_keeps_invalid_veto(grid):
    camera=base_from_optical(grid.camera);point=transform(np.array([[0.,0.,.8]]),camera)
    depth=np.full((512,512),2.,np.float32);depth[260,:]=np.nan
    assert measured_box_proof(point,np.linalg.inv(camera),depth,grid.camera,grid.p,.0125,.025)[0]
    depth[256,256]=np.nan
    assert not measured_box_proof(point,np.linalg.inv(camera),depth,grid.camera,grid.p,.0125,.025)[0]


def test_reobservation_still_requires_full_body_evidence_and_does_not_expand_prior():
    p=ThreeStagePolicy(load_three_stage(),'board');p.checker.anchor=np.zeros(3)
    assert p.start_reobservation(SimpleNamespace(time_s=0.),np.zeros(3)) is not None
    p.reobserve=None;p.grid.current_pose=np.array([.8,0,0]);p.grid.revision+=1
    assert p.start_reobservation(SimpleNamespace(time_s=1.),p.grid.current_pose) is None
    assert not np.isfinite(p.grid.free_at).any()


def test_warm_goal_keeps_pose_map_and_evidence_but_refreshes_stopped_reference():
    p=ThreeStagePolicy(load_three_stage(),'board');p.odometry.pose=np.array([1.,2.,.4]);p.grid.free_at[0,0,0]=5.
    p.odometry.reference='old';p.odometry.native_reference='old';p.terminal=True;p.status='arrived_rgbd_confirmed';old_grid=p.grid;old_epoch=p.epoch
    p.set_goal('fridge')
    assert p.grid is old_grid and p.grid.free_at[0,0,0]==5. and np.allclose(p.odometry.pose,[1,2,.4])
    assert p.odometry.reference is None and p.odometry.native_reference is None and p.epoch!=old_epoch


def test_exploration_ranks_measured_corridor_instead_of_blind_straight_departure():
    p=ThreeStagePolicy(load_three_stage(),'fridge');g=p.grid;g.time=0.
    xy=g.centers_xy;angle=np.arctan2(xy[:,1],xy[:,0]);radius=np.linalg.norm(xy,axis=1)
    selected=(angle>.35)&(angle<1.05)&(radius>.25)&(radius<1.5)
    cells=g.cells(xy[selected]);g.free_at[cells[:,0],cells[:,1],:]=0.
    _,goal=max(p.corridor_goals(np.zeros(3)),key=lambda x:x[0])
    assert .3<goal[2]<1.1 and not g.occupied.any()


@pytest.mark.parametrize('partial',[True,False])
def test_rejected_partial_keeps_identity_without_creating_fresh_confirmation(monkeypatch,partial):
    c=load_three_stage();target=AssociatedTargetTracker(c,'board',NativeAdapter(c))
    target.complete_anchor=True;target.observations=[(0,0.),(1,.4),(2,.8)];target.mask_center=.5
    target.fix=dict(sequence=2,time_s=.8,center=np.array([1.,0.,.8]),surface=np.array([1.,0.,.7]),normal=np.array([-1.,0.]),cropped=False)
    def candidate(self,frame,pose,detections):
        self.complete_anchor=False;self.observations=[];self.mask_center=0.
        if not partial:self.fix=dict(self.fix,sequence=frame.sequence,time_s=frame.time_s)
    monkeypatch.setattr(NativeTargetTracker,'update_native',candidate)
    target.update_native(SimpleNamespace(sequence=10,time_s=4.),np.zeros(3),[])
    assert target.complete_anchor==partial
    assert not target.confirmed(4.)
    assert target.fix['time_s']==(.8 if partial else 4.)


def test_alignment_replans_updated_position_without_resetting_start_prior():
    p=ThreeStagePolicy(load_three_stage(),'board');p.stage=3;p.checker.anchor=np.zeros(3)
    p.target=SimpleNamespace(complete_anchor=True,fix={'time_s':0.},goal=lambda:np.array([.2,0,0]))
    command=p._align(SimpleNamespace(time_s=.2),np.zeros(3),True)
    assert not command.any() and p.stage==2 and np.allclose(p.checker.anchor,0) and not p.terminal


@pytest.mark.parametrize('stopped',[False,True])
def test_approach_brakes_inside_position_tolerance_before_alignment(stopped):
    p=ThreeStagePolicy(load_three_stage(),'board');p.stage=2
    p.target=SimpleNamespace(complete_anchor=True,fix={'time_s':0.},goal=lambda:np.array([.07,0,.6]))
    p.local_command=lambda *args:pytest.fail('Must brake rather than continue approach')
    assert not p._travel(SimpleNamespace(time_s=.2),np.zeros(3),stopped).any()
    assert p.stage==(3 if stopped else 2)


def test_precision_rotates_without_translation_when_position_already_satisfied():
    p=ThreeStagePolicy(load_three_stage(),'board');p.checker.anchor=np.zeros(3)
    command=p.local_command(np.zeros(3),np.array([.07,0,.6]),precision=True)
    assert command is not None and command[0]==0 and command[1]>0


def test_full_depth_registration_measures_translation_and_yaw_and_rejects_one_wall():
    rng=np.random.default_rng(4)
    a=np.column_stack((np.full(400,1.2),rng.uniform(-1,1,400),rng.uniform(.15,1.1,400)))
    b=np.column_stack((rng.uniform(.1,2,400),np.full(400,.8),rng.uniform(.15,1.1,400)))
    source=np.concatenate((a,b));normals=np.concatenate((np.tile([1.,0,0],(400,1)),np.tile([0.,1.,0],(400,1))))
    angle=.04;rot=np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
    target=source.copy();target[:,:2]=source[:,:2]@rot.T+[.015,-.01];normals[:,:2]=normals[:,:2]@rot.T
    fit=fit_depth_se2_clouds(source,target,normals)
    assert fit is not None and np.max(abs(fit[0]-rot))<.002 and np.max(abs(fit[1]-[.015,-.01]))<.002
    assert fit_depth_se2_clouds(source[:400],target[:400],normals[:400]) is None
    floor=np.column_stack((rng.uniform(-1,1,(800,2)),np.zeros(800)))
    assert fit_depth_se2_clouds(floor,floor,np.tile([0.,0,1.],(800,1))) is None
