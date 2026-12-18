"""Clipped geometry cannot turn an unknown whole voxel into free map space."""
from types import SimpleNamespace
import numpy as np
from femto_dev.stage2_required_volume import convex_volume_depth_proof, certify_measured_convex_volume
from femto_dev.stage2_body import LayeredBodyChecker
from test_stage2_nav3d import free_world, obstacle


def measured_grid():
    camera = dict(K=[[20.,0.,16.],[0.,20.,16.],[0.,0.,1.]],pixel_center_offset=.5,
                  depth_min_m=.1,depth_max_m=5.)
    settings = dict(integration_max_depth_m=5.,depth_error_constant_m=.01,depth_error_quadratic_m=0.)
    depth = np.full((32,32),3.,np.float32)
    grid = SimpleNamespace(camera=camera,p=settings,time=2.,pose_budget=.01,
        dev=dict(static_memory_max_s=120.,static_pose_budget_m=.025,static_min_observations=2),
        archive=[(1.,0.,10,np.eye(4),depth),(1.1,.001,11,np.eye(4),depth)])
    vertices = np.array([[x,y,z] for x,y in [(-.02,-.01),(.02,-.01),(.02,.01),(-.02,.01)] for z in [1.,1.025]])
    return grid,vertices


def test_convex_volume_requires_the_entire_pixel_rectangle_and_depth_error():
    g,v = measured_grid();depth=g.archive[0][-1]
    assert convex_volume_depth_proof(v,np.eye(4),depth,g.camera,g.p)
    depth[15,15]=np.nan
    assert not convex_volume_depth_proof(v,np.eye(4),depth,g.camera,g.p)
    depth[:]=1.03
    assert not convex_volume_depth_proof(v,np.eye(4),depth,g.camera,g.p)
    depth[:]=1.04
    assert convex_volume_depth_proof(v,np.eye(4),depth,g.camera,g.p)


def test_clipped_volume_preserves_distinct_source_count_and_weakest_provenance():
    g,v=measured_grid();r=certify_measured_convex_volume(g,v)
    assert r['valid'] and r['source_sequences']==[11,10]
    assert r['weakest_time_s']==1. and r['weakest_pose_budget_m']==0.
    assert not r['free_voxel_written']
    g.archive[1]=(1.1,.001,10,np.eye(4),g.archive[1][-1])
    assert not certify_measured_convex_volume(g,v)['valid']


def test_clipped_volume_age_and_motion_budget_must_hold_through_future_braking():
    g,v=measured_grid()
    assert not certify_measured_convex_volume(g,v,evaluation_time_s=121.05)['valid']
    assert not certify_measured_convex_volume(g,v,evaluation_budget_m=.0255)['valid']
    assert certify_measured_convex_volume(g,v,evaluation_time_s=120.,evaluation_budget_m=.024)['valid']


def test_clip_does_not_accept_outside_frustum_or_unmeasured_depth():
    g,v=measured_grid()
    assert not convex_volume_depth_proof(v+[10.,0.,0.],np.eye(4),g.archive[0][-1],g.camera,g.p)
    assert not convex_volume_depth_proof(v+[0.,0.,-1.],np.eye(4),g.archive[0][-1],g.camera,g.p)
    assert not convex_volume_depth_proof(v*np.nan,np.eye(4),g.archive[0][-1],g.camera,g.p)


def test_body_clip_checks_the_full_margin_and_does_not_fill_an_unknown_cell(monkeypatch):
    import femto_dev.stage2_body as body
    g,checker=free_world();g.config['development']['stage2_navigation']['search'].update(
        positive_volume_fine_intersections=True,clipped_measured_body_intersections=True)
    point=np.array([[.49375,.06875,1.0375]])
    # Use a real rotated padded-body corner from the archived door failure.
    q=np.array([.4155049033682759,.1777560502453588,-1.1232979954906117])
    seen=[]
    def prove(grid,vertices,*args):
        seen.append(vertices.copy());return dict(valid=True)
    monkeypatch.setattr(body,'certify_measured_convex_volume',prove)
    old_free=g.free_at.copy();old_fine=dict(g.fine_free)
    assert checker._measured_required_parts(point,q,None,None).all()
    assert seen and np.isclose(seen[0][:,2].min(),1.025) and np.isclose(seen[0][:,2].max(),1.05)
    c,s=np.cos(q[2]),np.sin(q[2]);local=(seen[0][:,:2]-q[:2])@np.array([[c,-s],[s,c]])
    upper=g.config['robot']['collision_boxes_base'][1]
    half=np.asarray(upper['size'])[:2]/2+g.config['robot']['obstacle_margin_m']
    assert np.all(abs(local-np.asarray(upper['center'])[:2])<=half+1e-12)
    assert np.isclose((abs(local-np.asarray(upper['center'])[:2])-half).max(),0.)
    assert np.array_equal(g.free_at,old_free) and g.fine_free==old_fine


def test_one_unknown_proxy_piece_prevents_a_union_certificate(monkeypatch):
    import femto_dev.stage2_body as body
    g,checker=free_world()
    # Two thin proxy faces intersect the cell; proving one cannot prove both.
    checker.boxes=[dict(center=[0.,0.,.5],size=[.01,.01,.05]),
                   dict(center=[.005,0.,.5],size=[.01,.01,.05])]
    g.config['robot']['obstacle_margin_m']=0.
    calls=[]
    def prove(*args):
        calls.append(1);return dict(valid=len(calls)==1)
    monkeypatch.setattr(body,'certify_measured_convex_volume',prove)
    assert not checker._measured_required_parts(np.array([[0.,0.,.5]]),np.zeros(3),None,None).any()
    assert len(calls)==2


def test_measured_occupied_volume_vetoes_clipped_evidence_before_any_fallback(monkeypatch):
    g,checker=free_world();g.config['development']['stage2_navigation']['search']['clipped_measured_body_intersections']=True
    obstacle(g,[.25,0.,.15])
    monkeypatch.setattr(checker,'_measured_required_parts',lambda *a:(_ for _ in ()).throw(
        AssertionError('Occupied space cannot be waived by clipping.')))
    assert checker.assess(np.zeros(3))['reason']=='measured_obstacle_in_3d_body_sweep'
