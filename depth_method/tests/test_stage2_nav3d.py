"""Behavioral regressions for 3D shape, evidence, loop correction and recovery."""
from copy import deepcopy
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from rgbdnav.planning import advance

from femto_dev.stage2_nav3d import Nav3DPolicy, load_nav3d
from femto_dev.stage2_evidence import PersistentEvidenceMap
from femto_dev.stage2_evidence import DepthSource
from femto_dev.stage2_body import LayeredBodyChecker
from femto_dev.stage2_lattice import BodyLatticePlanner
from femto_dev.stage2_views3d import ObservationPlanner, potential_visibility
from femto_dev.stage2_slam import PoseGraph, Keyframe, compose, inverse, relative, verified_registration


def config(entry=True):
    c = load_nav3d(Path(__file__).resolve().parents[1]/'config/femto_stage2_nav3d_v4.json')
    c['mapping']['extent_m'] = 4.
    c['development']['stage2_navigation']['search']['soft_wall_budget_s'] = 8.
    # Retain coverage for the opt-in experimental entry controller. The
    # selected normal-observation default is tested explicitly below.
    if entry:
        c['development']['stage2_navigation']['target_approach_corridor']['enabled']=True
        c['development']['stage2_navigation']['approach_pending_endpoint_with_certified_prefix']=True
    return c


def free_world(entry=True):
    c = config(entry=entry)
    grid = PersistentEvidenceMap(c)
    grid.time = 0.
    grid.free_at[:] = 0.
    grid.current_pose = np.array([-1.5,-1.5,0.])
    grid.revision += 1
    return grid,LayeredBodyChecker(grid)


def obstacle(grid, xyz):
    cell = grid.cells(np.asarray(xyz)[:2])
    z = np.argmin(abs(grid.z-xyz[2]))
    grid.occupied[cell[0],cell[1],z] = True
    grid.revision += 1


def test_overhang_does_not_become_a_full_height_chassis_obstacle():
    grid,checker = free_world()
    obstacle(grid,[.25,0.,.9])
    assert checker.assess(np.zeros(3))['valid']
    obstacle(grid,[.25,0.,.15])
    assert checker.assess(np.zeros(3))['reason'] == 'measured_obstacle_in_3d_body_sweep'


def test_upper_body_obstacle_cannot_be_ignored_by_a_low_slice():
    grid,checker = free_world()
    obstacle(grid,[.05,0.,.9])
    report = checker.assess(np.zeros(3))
    assert not report['valid'] and len(report['occupied_xyz'])


def test_actual_body_gaps_are_neither_geometry_nor_free_evidence():
    grid,checker = free_world()
    obstacle(grid,[.25,0.,.5])
    assert checker.assess(np.zeros(3))['valid']
    grid.free_at.fill(-np.inf)
    grid.revision += 1
    report = checker.assess(np.zeros(3))
    assert not report['valid'] and len(report['missing_xyz'])


def test_sweep_rejects_a_middle_collision_when_endpoints_are_free():
    grid,checker = free_world()
    obstacle(grid,[0.,0.,.15])
    assert checker.assess(np.array([-.8,0.,0.]))['valid']
    assert checker.assess(np.array([.8,0.,0.]))['valid']
    ok,report = checker.motion(np.array([-.8,0.,0.]),[.12,0.],1.6/.12,details=True)
    assert not ok and report['time_into_motion_s'] > 0


def test_search_uses_3d_shape_without_an_occupied_column_veto(monkeypatch):
    import femto_dev.stage2_lattice as lattice
    # Test shape feasibility independently of shared-machine scheduling.
    # The soft wall deadline has a separate behavioral regression below.
    monkeypatch.setattr(lattice,'time',SimpleNamespace(monotonic=lambda:0.))
    grid,checker = free_world()
    # A high obstacle at x=.25 overlaps the final chassis projection while
    # remaining outside the actual upper body for this whole straight route.
    obstacle(grid,[.25,0.,.9])
    planner = BodyLatticePlanner(grid.config)
    result = planner.route(checker,np.array([-.5,0.,0.]),np.zeros(3))
    assert result['complete'] and result['commands']
    assert result['full_body_3d_checked'] and not result['projected_column_veto']
    q = np.asarray(result['path'][0])
    for command in result['commands']:
        assert checker.motion(q,command,result['primitive_s'])
        from rgbdnav.planning import advance
        q = advance(q,command,result['primitive_s'])


def test_search_cannot_move_through_unseen_body_volume():
    grid,checker = free_world()
    grid.free_at.fill(-np.inf)
    grid.current_pose = np.zeros(3)
    grid.revision += 1
    before = grid.free_at.copy()
    result = BodyLatticePlanner(grid.config).route(checker,np.zeros(3),np.array([.8,0.,0.]))
    assert not result['complete'] and not result['commands']
    assert result['blocker']['missing_xyz_count'] > 0
    assert np.array_equal(before,grid.free_at)


def test_structure_memory_expires_by_age_and_pose_quality_without_refreshing_time():
    grid,_ = free_world()
    grid.free_at[:] = 0.
    grid.seen[:] = 2
    grid.time = 20.
    assert grid.free_voxels().all()
    grid.pose_budget = .03
    assert not grid.free_voxels().any()
    grid.pose_budget = 0.
    grid.time = 121.
    assert not grid.free_voxels().any()
    assert np.all(grid.free_at == 0.)


def narrow_aperture_depth_sequence(interval=.1):
    from rgbdnav.contracts import base_from_optical,transform
    c = config()
    c['development']['stage2_navigation']['evidence']['source_interval_s'] = interval
    g = PersistentEvidenceMap(c)
    point = transform(np.array([[0.,0.,1.]]),base_from_optical(g.camera))[0]
    xy,z = g.resolution/4,g.z_resolution/2
    key = np.r_[np.floor((point[:2]-g.origin)/xy),np.floor((point[2]-g.p['z_min_m'])/z)].astype(int)
    center = np.r_[g.origin+(key[:2]+.5)*xy,g.p['z_min_m']+(key[2]+.5)*z]
    corners = center+np.array([[x*xy,y*xy,k*z] for x in [-.5,.5] for y in [-.5,.5] for k in [-.5,.5]])
    optical = transform(corners,np.linalg.inv(base_from_optical(g.camera)))
    k = np.asarray(g.camera['K'])
    uv = optical[:,:2]/optical[:,2,None]*np.diag(k)[:2]+k[:2,2]-.5
    lo,hi = np.floor(uv.min(0)).astype(int),np.ceil(uv.max(0)).astype(int)
    valid = np.full((512,512),np.nan,np.float32)
    valid[lo[1]:hi[1]+1,lo[0]:hi[0]+1] = 2.
    empty = np.full_like(valid,np.nan)
    frames = [SimpleNamespace(depth_m=depth,time_s=i*.1,sequence=i)
              for i,depth in enumerate([empty,valid,valid.copy(),empty.copy()])]
    return g,key,center,frames


def test_short_real_visibility_window_retains_both_proofs_without_freeing_the_parent_voxel():
    dense,key,center,frames = narrow_aperture_depth_sequence(.1)
    sparse,_,_,_ = narrow_aperture_depth_sequence(.3)
    for frame in frames:
        dense.integrate(frame,np.zeros(3))
        sparse.integrate(frame,np.zeros(3))
    assert [a[2] for a in dense.archive]==[0,1,2,3]
    assert [a[2] for a in sparse.archive]==[0,3]
    assert dense.fine_certified(np.asarray([key]),np.asarray([center]))[0]
    assert not sparse.fine_certified(np.asarray([key]),np.asarray([center]))[0]
    parent = tuple(key//[4,4,2])
    assert not dense.free_voxels()[parent]
    assert not np.isfinite(dense.free_at[parent])


def test_retained_and_query_depths_share_one_immutable_buffer_after_caller_changes():
    g,_,_,frames = narrow_aperture_depth_sequence()
    g.integrate(frames[0],np.zeros(3))
    assert g.sources[0].depth is g.archive[0][4]
    assert not g.sources[0].depth.flags.writeable
    frames[0].depth_m[0,0] = 2.
    assert np.isnan(g.sources[0].depth[0,0])
    assert g.stats['retained_depth_storage_bytes']==512*512*4


def test_graph_rebuild_preserves_dense_proofs_and_buffer_sharing():
    g,key,center,frames = narrow_aperture_depth_sequence()
    shift = np.zeros(3)
    slam = SimpleNamespace(correction_revision=0,anchor_id=0,source_pose=lambda i,q:q+shift)
    g.slam = slam
    for frame in frames:g.integrate(frame,np.zeros(3))
    assert g.fine_certified(np.asarray([key]),np.asarray([center]))[0]
    shift[0] = .025
    slam.correction_revision = 1
    g.integrate(SimpleNamespace(depth_m=frames[-1].depth_m,time_s=.4,sequence=4),shift.copy())
    moved_key = key+np.array([2,0,0])
    assert g.fine_certified(np.asarray([moved_key]),np.asarray([center+shift]))[0]
    assert [a[2] for a in g.archive]==[0,1,2,3,4]
    assert all(source.depth is entry[4] for source,entry in zip(g.sources,g.archive))


def test_view_predictions_never_change_any_map_evidence():
    grid,checker = free_world()
    before = (grid.free_at.copy(),grid.occupied.copy(),grid.seen.copy())
    probes = ObservationPlanner(grid.config).probes(checker,None,np.zeros(3))
    potential_visibility(grid,np.zeros(3),probes)
    for expected,actual in zip(before,[grid.free_at,grid.occupied,grid.seen]):
        assert np.array_equal(expected,actual)


def test_observation_planner_can_choose_translation_instead_of_an_in_place_spin(monkeypatch):
    import femto_dev.stage2_views3d as module
    grid,checker = free_world()
    probes = np.array([[.5,.2,.9],[.7,.2,.9]])
    monkeypatch.setattr(module,'potential_visibility',lambda grid,q,points:np.full(len(points),q[0]>.02))
    choice = ObservationPlanner(grid.config).select(checker,np.zeros(3),probes,[],lambda *a:True)
    assert choice is not None and choice['pose'][0] > .02
    assert choice['commands'][0]['vw'][0] > 0


def test_observation_approach_is_rejected_if_its_motion_gate_fails():
    grid,checker = free_world()
    probes = np.array([[.5,.2,.9]])
    choice = ObservationPlanner(grid.config).select(checker,np.zeros(3),probes,[],lambda *a:False)
    assert choice is None


def test_zero_prediction_can_select_a_bounded_safe_diagnostic_without_writing_map(monkeypatch):
    import femto_dev.stage2_views3d as module
    grid,checker = free_world()
    monkeypatch.setattr(module,'potential_visibility',lambda grid,q,points:np.zeros(len(points),bool))
    before = grid.free_at.copy(),grid.occupied.copy()
    planner = ObservationPlanner(grid.config)
    choice = planner.select(checker,np.zeros(3),[[.2,0,1.05]],[],lambda *a:True)
    assert choice is not None and choice['diagnostic_only'] and choice['predicted_gain'] == 0
    assert planner.select(checker,np.zeros(3),[[.2,0,1.05]],[],lambda *a:True,
                          allow_diagnostic=False) is None
    assert np.array_equal(grid.free_at,before[0]) and np.array_equal(grid.occupied,before[1])


def test_observation_search_can_turn_then_translate_to_a_visible_baseline(monkeypatch):
    import femto_dev.stage2_views3d as module
    grid,checker = free_world()
    monkeypatch.setattr(module,'potential_visibility',lambda grid,q,points:np.full(len(points),q[1]>.04))
    actual = checker.motion
    # A narrow certified corridor permits turning, then a straight departure,
    # while every moving turn is blocked. Final yaw alone cannot gain a view.
    monkeypatch.setattr(checker,'motion',lambda q,c,t:False if c[0] and c[1] else actual(q,c,t))
    choice = ObservationPlanner(grid.config).select(checker,np.zeros(3),[[.5,.2,.9]],[],lambda *a:True,
                                                   allow_diagnostic=False)
    assert choice is not None and choice['pose'][1]>.04
    commands = choice['commands']
    assert commands[0]['vw'][0] == 0 and any(c['vw'][0]>0 for c in commands[1:])


def test_positive_view_prediction_cannot_skip_a_blocked_translation_edge(monkeypatch):
    import femto_dev.stage2_views3d as module
    grid,checker = free_world()
    monkeypatch.setattr(module,'potential_visibility',lambda grid,q,points:np.full(len(points),np.linalg.norm(q[:2])>.02))
    monkeypatch.setattr(checker,'motion',lambda q,c,t:c[0]==0)
    choice = ObservationPlanner(grid.config).select(checker,np.zeros(3),[[.5,.2,.9]],[],lambda *a:True,
                                                   allow_diagnostic=False)
    assert choice is None


def test_long_lookahead_cannot_withdraw_a_leased_safe_short_prefix(monkeypatch):
    p = Nav3DPolicy(config(),'board')
    p.settings['exploration_corridors'] = None  # Isolate optional-view fallback from departure selection.
    p.stage = 2
    p.grid.time = 1.
    p.grid.free_at[:] = 1.
    p.grid.current_pose = np.zeros(3)
    p.grid.revision += 1
    p.last_view_pose = np.array([-.1,0.,0.])
    p.last_progress_pose = np.zeros(3)
    p.last_progress_s = 1.
    p.route = dict(path=[[0.,0.,0.],[.1,0.,0.]],commands=[[.12,0.]],complete=False,
                   map_revision=p.grid.revision,blocker=dict(reason='unobserved_new_3d_body_volume'))
    p.route_goal = np.array([.9,0.,0.])
    p.route_time = 1.
    actual = p.checker.motion
    report = dict(valid=False,reason='unobserved_new_3d_body_volume',map_revision=p.grid.revision,
                  missing_xyz=np.array([[.5,0.,1.05]]),occupied_xyz=np.empty((0,3)))
    def motion(q,c,t,details=False):
        if t>1.:
            return (False,report) if details else False
        return actual(q,c,t,details=details)
    monkeypatch.setattr(p.checker,'motion',motion)
    def no_informative_view(*args,**kwargs):
        assert not kwargs['allow_diagnostic']
        p.observation_planner.last_search = dict(reason='no_positive_prediction')
        return None
    monkeypatch.setattr(p.observation_planner,'select',no_informative_view)
    command = p._travel(SimpleNamespace(time_s=1.),np.zeros(3),True)
    assert command[0]>0 and p.status == 'nav3d_certified_short_prefix'
    assert p._gate(np.zeros(3),command) and p.view is None and not p.terminal


def short_route_at_an_unknown_boundary():
    p = Nav3DPolicy(config(),'board')
    p.stage = 2
    p.settings['exploration_corridors'] = None
    p.grid.time = 1.
    p.grid.free_at[:] = 1.
    g = p.grid
    xs = g.origin[0]+(np.arange(g.size)+.5)*g.resolution
    # Upper body volume beyond the selected nearby goal is unobserved. The
    # current pose, complete short connector and braking room are measured.
    g.free_at[np.ix_(xs>.35,np.ones(g.size,bool),g.z>.8)] = -np.inf
    g.current_pose = np.zeros(3)
    g.revision += 1
    p.route = dict(path=[[0.,0.,0.],[.1,0.,0.]],commands=[[.08,0.]],complete=False,
                   map_revision=g.revision,blocker=dict(reason='unobserved_new_3d_body_volume'))
    p.route_time = 1.
    p.route_goal = np.array([.1,0.,0.])
    return p


def test_preemptive_view_does_not_demand_evidence_beyond_the_selected_goal(monkeypatch):
    p = short_route_at_an_unknown_boundary()
    assert p.checker.motion(np.zeros(3),[.08,0.],.1/.08)
    assert not p.checker.motion(np.zeros(3),[.08,0.],4.)
    monkeypatch.setattr(p,'_begin_observation',lambda *a,**k:(_ for _ in ()).throw(
        AssertionError('The unseen continuation beyond our goal is not required.')))
    command = p._travel(SimpleNamespace(time_s=1.,sequence=10),np.zeros(3),True)
    assert command[0]>0 and p.status=='nav3d_exploration'


def test_partial_search_without_a_blocker_does_not_create_an_observation_failure(monkeypatch):
    p = short_route_at_an_unknown_boundary()
    p.route['blocker'] = None
    p.route_goal = np.array([.9,0.,0.])
    monkeypatch.setattr(p,'_begin_observation',lambda *a,**k:(_ for _ in ()).throw(
        AssertionError('Search exhaustion is not a measured evidence boundary.')))
    command = p._travel(SimpleNamespace(time_s=1.,sequence=10),np.zeros(3),True)
    assert command[0]>0 and p.view is None


def rotation_view_policy():
    p = Nav3DPolicy(config(),'board')
    p.grid.time = 0.
    p.grid.free_at[:] = 0.
    p.grid.revision += 1
    p.view = dict(started=0.,mode='move',edge=0,edge_start=[0.,0.,0.],edge_goal=[0.,0.,-.24],
                  commands=[dict(vw=[0.,-.25],duration_s=.96)],probes=[],initial_free=[],
                  predicted_gain=.15,observed_sequences=[])
    return p


def test_observation_turn_keeps_its_yaw_when_small_xy_slip_crosses_position_tolerance():
    p = rotation_view_policy()
    pose = np.array([0.,-.02,-.20])
    p.grid.current_pose = pose.copy()
    command = p._execute_observation(SimpleNamespace(time_s=.5),pose,False)
    # Bearing toward the old XY is positive, but the certified yaw target
    # requires a negative turn. Do not reverse to chase that anchor.
    assert command[0] == 0 and command[1] < 0
    assert np.array_equal(p.view['edge_goal'],[0.,0.,-.24])
    p._execute_observation(SimpleNamespace(time_s=.6,sequence=6),np.array([0.,-.02,-.24]),True)
    assert p.view['mode'] == 'observe'


def test_observation_turn_stops_and_replans_when_measured_slip_exceeds_its_bound():
    p = rotation_view_policy()
    p.settings['views']['hold_and_reanchor_turn_after_drift'] = False
    command = p._execute_observation(SimpleNamespace(time_s=.5),np.array([0.,-p.settings['views']['rotation_position_drift_m']-.01,-.20]),False)
    assert not command.any() and p.view is None
    assert p.status == 'nav3d_observation_rotation_drift_replan'


def test_translation_edge_keeps_alignment_after_it_has_reached_the_position():
    p = rotation_view_policy()
    p.view['commands'][0]['vw'] = [.06,0.]
    p.view['edge_goal'] = [.1,0.,-.24]
    p._execute_observation(SimpleNamespace(time_s=.5),np.array([.09,0.,-.20]),False)
    assert p.view['edge_position_reached']
    # During final yaw correction the estimated XY changes past 1.5 cm. Keep
    # the original yaw target and configured drift bound instead of steering back to XY.
    command = p._execute_observation(SimpleNamespace(time_s=.6),np.array([.09,-.014,-.205]),False)
    assert command[0]==0 and command[1]<0 and np.array_equal(p.view['edge_goal'],[.1,0.,-.24])
    p._execute_observation(SimpleNamespace(time_s=.7,sequence=7),np.array([.09,-.014,-.24]),True)
    assert p.view['mode']=='observe'


def test_measured_background_support_uses_returns_above_the_navigation_height_without_free_writes():
    from femto_dev.stage2_views3d import MeasuredReturnSupport
    from rgbdnav.contracts import pose_matrix,base_from_optical,transform
    grid,_ = free_world()
    grid.time = 1.
    depth = np.full((512,512),2.,np.float32)
    yy,xx = np.mgrid[:512,:512]
    depth[(xx+.5-256)**2+(yy+.5-256)**2>256**2] = np.nan
    camera = pose_matrix(np.zeros(3))@base_from_optical(grid.camera)
    grid.archive = [(0.,0.,0,np.linalg.inv(camera),depth),(.1,0.,1,np.linalg.inv(camera),depth)]
    before = grid.free_at.copy(),grid.occupied.copy()
    returns = MeasuredReturnSupport(grid,grid.config['development']['stage2_navigation']['views'])
    assert (returns.cloud[:,2]>grid.p['z_max_m']).any()
    points = transform(np.array([[0.,-.3,.5],[0.,-1.5,2.5]]),camera)
    assert np.array_equal(returns.support(np.zeros(3),points,np.ones(2,bool)),[True,False])
    assert np.array_equal(grid.free_at,before[0]) and np.array_equal(grid.occupied,before[1])


def test_unreachable_positive_predictions_cannot_starve_a_safe_simple_diagnostic(monkeypatch):
    import femto_dev.stage2_views3d as module
    grid,checker = free_world()
    grid.config['development']['stage2_navigation']['views']['maximum_path_checks'] = 1
    monkeypatch.setattr(module,'potential_visibility',lambda g,q,points:np.full(len(points),np.linalg.norm(q[:2])>.02))
    monkeypatch.setattr(checker,'motion',lambda q,c,t:c[0]==0)
    planner = ObservationPlanner(grid.config)
    choice = planner.select(checker,np.zeros(3),[[.3,0.,1.05]],[],lambda *a:True)
    assert choice is not None and choice['diagnostic_only']
    assert all(edge['vw'][0] == 0 for edge in choice['commands'])
    assert planner.last_search['checked'] == 1 and planner.last_search['used_reserved_fallback']


def test_shared_failed_departures_do_not_exhaust_the_distinct_path_budget(monkeypatch):
    import femto_dev.stage2_views3d as module
    grid,checker = free_world()
    grid.config['development']['stage2_navigation']['views'].update(soft_search_budget_s=20.,maximum_path_checks=2000)
    monkeypatch.setattr(module,'potential_visibility',lambda g,q,points:np.full(len(points),np.linalg.norm(q[:2])>.02))
    monkeypatch.setattr(checker,'motion',lambda q,c,t:c[0]==0)
    planner = ObservationPlanner(grid.config)
    assert planner.select(checker,np.zeros(3),[[.3,0.,1.05]],[],lambda *a:True,
                          allow_diagnostic=False) is None
    assert planner.last_search['shared_prefix_pruned'] > 0
    assert planner.last_search['checked'] < planner.last_search['hypotheses']/2


def test_fine_prefix_can_bridge_a_gap_smaller_than_the_lattice_primitives():
    grid,checker = free_world()
    grid.current_pose = np.zeros(3)
    # Only a few centimetres remain before a real wall. All 4.5 cm forward
    # primitives and the coarse turns fail; a separately checked 1 cm step fits.
    for y in np.arange(-1.95,1.96,.05):
        obstacle(grid,[.375,y,.15])
    goal = np.array([.9,0.,0.])
    coarse = BodyLatticePlanner(grid.config).route(checker,np.zeros(3),goal)
    assert not coarse['commands']
    p = Nav3DPolicy(grid.config,'board')
    p.grid,p.checker = grid,checker
    command = p._certified_incremental_prefix(np.zeros(3),goal)
    assert command is not None and 0<command[0]<=.025
    assert p._gate(np.zeros(3),command)


def test_fine_prefix_cannot_turn_unknown_space_into_a_free_motion():
    grid,checker = free_world()
    grid.current_pose = np.zeros(3)
    grid.free_at.fill(-np.inf)
    grid.revision += 1
    p = Nav3DPolicy(grid.config,'board')
    p.grid,p.checker = grid,checker
    assert p._certified_incremental_prefix(np.zeros(3),np.array([.9,0.,0.])) is None
    assert not np.isfinite(grid.free_at).any()


def test_blocked_remembered_endpoint_keeps_an_outward_reobservation_goal(monkeypatch):
    p = Nav3DPolicy(config(),'board')
    p.stage = 2
    p.grid.time = 1.
    p.grid.free_at[:] = 1.
    p.grid.revision += 1
    p.target = SimpleNamespace(complete_anchor=True,fix=dict(time_s=1.,normal=np.array([1.,0.])))
    monkeypatch.setattr(p.docking_candidates,'assess',lambda *a:(
        dict(status='rejected_obstacle',source_sequence=0),np.array([.5,0.,0.])))
    goals = []
    def route(checker,start,goal,**kwargs):
        goals.append((goal.copy(),kwargs['require_yaw']))
        return dict(path=[start.tolist(),[.09,0.,0.]],commands=[[.12,0.]],complete=False,
                    progress_m=.09,map_revision=p.grid.revision,blocker=None)
    monkeypatch.setattr(p.body_planner,'route',route)
    command = p._travel(SimpleNamespace(time_s=1.),np.zeros(3),True)
    assert goals and np.allclose(goals[0][0],[.98,0.,0.]) and goals[0][1]
    assert command[0]>0 and p.status=='nav3d_target_observation_approach'
    assert p.stage == 2  # Reobservation does not declare endpoint arrival or alignment.


def test_partial_body_cell_inside_fixed_prior_does_not_require_its_external_remainder():
    grid,checker = free_world()
    grid.free_at.fill(-np.inf)
    checker.anchor = np.array([-.017,-.012,0.])
    pose = np.array([.267,-.072,-.324])
    points = np.array([[.46875,.08125,z] for z in [1.0375,1.0625,1.0875]])
    half = [.00625,.00625,.0125]
    assert not checker._prior(points,half).any()
    assert checker._clipped_prior(points,half,pose).all()
    assert grid.dev['cleared_start_radius_m'] == .5
    assert np.array_equal(checker.anchor,[-.017,-.012,0.])
    assert not np.isfinite(grid.free_at).any() and not grid.occupied.any()


def test_clipped_prior_rejects_a_required_vertex_outside_the_original_disk():
    grid,checker = free_world()
    checker.anchor = np.zeros(3)
    point = np.array([[.425,.25,1.]])
    # The cell centre is inside; the full required square has an outside
    # corner. The checker must test every intersection vertex, not its centre.
    assert np.linalg.norm(point[0,:2]) < .5
    assert not checker._clipped_prior(point,[.00625,.00625,.0125],np.array([.3,0.,0.])).any()
    checker.anchor = np.array([-.017,-.012,0.])
    assert not checker._clipped_prior(np.array([[.46875,.08125,1.0625]]),
        [.00625,.00625,.0125],np.array([.287,-.072,-.324])).any()


def test_measured_obstacles_still_veto_clipped_start_prior_certificates():
    grid,checker = free_world()
    checker.anchor = np.array([-.017,-.012,0.])
    obstacle(grid,[.46875,.08125,1.0375])
    report = checker.assess(np.array([.267,-.072,-.324]))
    assert not report['valid'] and report['reason']=='measured_obstacle_in_3d_body_sweep'


def test_exact_prior_clipping_does_not_authorize_a_taller_start_volume(tmp_path):
    import json
    import pytest
    from pathlib import Path
    settings = json.loads((Path(__file__).resolve().parents[1]/'config/femto_stage2_nav3d_v4.json').read_text())
    settings['start_prior_z_bounds_m'] = [.05,1.5]
    path = tmp_path/'unregistered_height.json'
    path.write_text(json.dumps(settings))
    with pytest.raises(ValueError,match='height bounds'):
        load_nav3d(path)


def test_lateral_view_constraint_requires_a_certified_translated_baseline(monkeypatch):
    import femto_dev.stage2_views3d as module
    grid,checker = free_world()
    monkeypatch.setattr(module,'potential_visibility',lambda g,q,points:np.full(len(points),np.linalg.norm(q[:2])>.02))
    choice = ObservationPlanner(grid.config).select(checker,np.zeros(3),[[.5,0.,1.]],[],lambda *a:True,
        allow_diagnostic=False,minimum_lateral_baseline_m=.15)
    assert choice is not None and abs(choice['pose'][1]) >= .15
    assert any(edge['vw'][0]>0 for edge in choice['commands'])


def test_completed_unproductive_depth_view_requests_a_lateral_baseline(monkeypatch):
    p = rotation_view_policy()
    p.view.update(mode='observe',until=.4,probes=[[.7,0.,1.]],initial_free=[True],observed_sequences=[5])
    p._execute_observation(SimpleNamespace(time_s=.5,sequence=6),np.zeros(3),True)
    assert p.view is None and p.require_lateral_baseline
    def select(*args,**kwargs):
        assert kwargs['minimum_lateral_baseline_m'] == .15
        p.observation_planner.last_search = dict(reason='no_certified_candidate_in_bounded_search')
        return None
    monkeypatch.setattr(p.observation_planner,'select',select)
    p._begin_observation(SimpleNamespace(time_s=.6),np.zeros(3),True,None,'test_measured_no_gain')


def test_safe_translated_preparation_never_executes_its_unknown_final_turn(monkeypatch):
    import femto_dev.stage2_views3d as module
    grid,checker = free_world()
    settings = grid.config['development']['stage2_navigation']['views']
    settings.update(soft_search_budget_s=30.,maximum_path_checks=300,context_gain_weight=0.,
                    measured_return_support=False,preturn_angles_rad=[np.pi/2],
                    translation_durations_s=[4.],translation_rates_rad_s=[0.],angles_rad=[-np.pi/2])
    monkeypatch.setattr(module,'potential_visibility',lambda g,q,pts:
                        np.full(len(pts),q[1]>.15 and abs(q[2])<.1))
    def motion(q,c,t):
        valid = not (q[1]>.15 and c[0]==0)
        checker.last_reason = 'valid' if valid else 'unobserved_new_3d_body_volume'
        return valid
    monkeypatch.setattr(checker,'motion',motion)
    choice = ObservationPlanner(grid.config).select(checker,np.zeros(3),[[.5,0.,1.]],[],lambda *a:True,
        allow_diagnostic=False,minimum_lateral_baseline_m=.15)
    assert choice['preparatory'] and not choice['ultimate_view_certified']
    assert choice['pose'][1]>.15 and abs(choice['pose'][2]-np.pi/2)<1e-8
    assert abs(choice['ultimate_hypothesis_pose'][2])<1e-8
    assert len(choice['commands'])==2 and choice['commands'][-1]['vw'][0]>0
    checker.last_reason = 'measured_obstacle_in_3d_body_sweep'
    def occupied(q,c,t):
        checker.last_reason = 'measured_obstacle_in_3d_body_sweep'
        return motion(q,c,t) if q[1]<=.15 or c[0]!=0 else False
    monkeypatch.setattr(checker,'motion',occupied)
    assert ObservationPlanner(grid.config).select(checker,np.zeros(3),[[.5,0.,1.]],[],lambda *a:True,
        allow_diagnostic=False,minimum_lateral_baseline_m=.15) is None


def test_unproductive_view_preempts_further_mission_translation(monkeypatch):
    p = Nav3DPolicy(config(),'board')
    p.require_lateral_baseline = True
    calls = []
    monkeypatch.setattr(p,'_begin_observation',lambda *a,**k:calls.append(a[-1]) or np.zeros(2))
    monkeypatch.setattr(p.body_planner,'route',lambda *a,**k:(_ for _ in ()).throw(AssertionError('mission moved before observing')))
    assert not p._travel(SimpleNamespace(time_s=1.),np.zeros(3),True).any()
    assert calls==['measured_view_requires_lateral_baseline']


def known_endpoint_after_unproductive_view(monkeypatch):
    p = Nav3DPolicy(config(),'board')
    p.stage = 2
    p.grid.time = 1.
    p.grid.free_at[:] = 1.
    p.grid.revision += 1
    p.require_lateral_baseline = True
    p.target.complete_anchor = True
    p.target.fix = dict(time_s=1.,normal=np.array([-1.,0.]),center=np.array([1.,0.,.8]))
    goal = np.array([.3,0.,0.])
    monkeypatch.setattr(p.docking_candidates,'assess',lambda *a:(dict(status='certified_endpoint'),goal))
    return p


def test_certified_target_progress_takes_precedence_over_a_stale_lateral_view_request(monkeypatch):
    p = known_endpoint_after_unproductive_view(monkeypatch)
    monkeypatch.setattr(p,'_begin_observation',lambda *a,**k:(_ for _ in ()).throw(
        AssertionError('An independently certified task route is available.')))
    command = p._travel(SimpleNamespace(time_s=1.),np.zeros(3),True)
    assert command[0]>0 and p.status=='nav3d_target_approach'
    assert p._gate(np.zeros(3),command)
    assert p.stage==2 and not p.terminal


def test_target_priority_still_requests_evidence_when_its_connector_is_blocked(monkeypatch):
    p = known_endpoint_after_unproductive_view(monkeypatch)
    monkeypatch.setattr(p.body_planner,'route',lambda *a,**k:
        dict(path=[[0.,0.,0.]],complete=False,progress_m=0.,map_revision=p.grid.revision,
             blocker=dict(reason='unobserved_new_3d_body_volume')))
    monkeypatch.setattr(p,'_certified_incremental_prefix',lambda *a:None)
    calls=[]
    monkeypatch.setattr(p,'_begin_observation',lambda *a,**k:calls.append(a[-1]) or np.zeros(2))
    command = p._travel(SimpleNamespace(time_s=1.),np.zeros(3),True)
    assert not command.any() and p.require_lateral_baseline
    assert calls==['route_evidence_boundary']


def test_measured_new_obstacle_is_information_even_without_new_free_space():
    p = rotation_view_policy()
    point = [.7,0.,float(p.grid.z[-2])]
    p.view.update(mode='observe',until=.4,probes=[point],initial_free=[True],initial_occupied=[False],
                  observed_sequences=[5])
    obstacle(p.grid,point)
    p._execute_observation(SimpleNamespace(time_s=.5,sequence=6),np.zeros(3),True)
    assert not p.require_lateral_baseline
    assert p.observation_effect['newly_occupied_blocker_samples']==1
    assert p.observation_effect['newly_free_blocker_samples']==0


def test_pending_view_certifies_only_a_small_turn_then_requires_new_stopped_frames(monkeypatch):
    p = rotation_view_policy()
    p.view = None
    p.pending_observation = dict(anchor_id=0,ultimate_hypothesis_pose=[0.,0.,1.],
                                probes=[],context_probes=[],predicted_gain=1.)
    monkeypatch.setattr(p.checker,'motion',lambda q,c,t:t<=1.60001)
    monkeypatch.setattr(p,'_gate',lambda *args:True)
    command = p._resume_observation(SimpleNamespace(time_s=0.,sequence=0),np.zeros(3),True)
    assert command[1]>0 and p.view['preparatory']
    assert p.view['commands'][0]['duration_s']==1.6
    assert p.view['ultimate_hypothesis_pose']==[0.,0.,1.]
    p._execute_observation(SimpleNamespace(time_s=1.6,sequence=16),np.array([0.,0.,.4]),True)
    assert p.view['mode']=='observe' and p.pending_observation is None
    p._execute_observation(SimpleNamespace(time_s=2.3,sequence=23),np.array([0.,0.,.4]),True)
    assert p.view is None and p.pending_observation is not None
    assert p.view_total_s==2.3 and p.view_count==1


def test_exploration_prefers_a_certified_side_corridor_and_keeps_its_world_goal(monkeypatch):
    p = Nav3DPolicy(config(),'board')
    from rgbdnav.planning import advance
    def motion(q,c,t,details=False):
        following = advance(q,c,t)
        limit = .6 if abs(q[2]-np.pi/2)<.05 else .2
        valid = c[0]==0 or np.linalg.norm(following[:2])<=limit+1e-8
        return (valid,None) if details else valid
    monkeypatch.setattr(p.checker,'motion',motion)
    goal = p._certified_exploration_goal(np.zeros(3))
    assert abs(goal[0])<1e-8 and goal[1]>.45 and goal[2]==np.pi/2
    # Camera yaw changes during the departure; the waypoint must not rotate
    # with it or be replaced by a newly generated blind forward hypothesis.
    assert np.array_equal(goal,p._certified_exploration_goal(np.array([0.,0.,.7])))
    monkeypatch.setattr(p,'_gate',lambda *a:True)
    command = p._travel(SimpleNamespace(time_s=1.),np.zeros(3),True)
    assert command[0]==0 and command[1]>0
    assert p.status=='nav3d_face_certified_exploration_corridor'
    p._travel(SimpleNamespace(time_s=1.1),np.array([0.,0.,np.pi/2-.04]),True)
    assert p.exploration_departure['heading_prepared']


def test_prepared_departure_follows_current_bearing_after_xy_drift_instead_of_repeating_the_seed_turn():
    p = Nav3DPolicy(config(),'board')
    p.stage = 2
    p.grid.time = 1.
    p.grid.free_at[:] = 1.
    p.grid.revision += 1
    p.exploration_departure = dict(anchor_id=0,goal=[.5,0.,0.],heading_prepared=True)
    pose = np.array([.05,.04,.12])
    command = p._travel(SimpleNamespace(time_s=1.),pose,True)
    assert command[0]>0 and command[1]<0
    assert p.status=='nav3d_exploration' and p._gate(pose,command)


def test_turn_drift_collects_new_depth_then_reanchors_xy_without_losing_yaw_or_budget():
    p = rotation_view_policy()
    pose = np.array([0.,-.08,-.20])
    command = p._execute_observation(SimpleNamespace(time_s=.5,sequence=5),pose,False)
    assert not command.any() and p.view['mode']=='observe'
    p._execute_observation(SimpleNamespace(time_s=.6,sequence=6),pose,True)
    p._execute_observation(SimpleNamespace(time_s=1.2,sequence=12),pose,True)
    assert p.view['mode']=='move' and p.view['started']==0.
    assert np.array_equal(p.view['edge_goal'],[0.,-.08,-.24])
    command = p._execute_observation(SimpleNamespace(time_s=1.3,sequence=13),pose,False)
    assert command[0]==0 and command[1]<0


def test_interrupted_full_view_does_not_claim_its_ultimate_view_was_executed():
    p = rotation_view_policy()
    p._finish_view(SimpleNamespace(time_s=.5),'nav3d_observation_path_changed')
    assert not p.observation_effect['ultimate_view_executed']


def test_measured_view_information_rejects_one_wall_but_supports_an_orthogonal_corner():
    from femto_dev.stage2_observability import se2_information
    y = np.linspace(-1.,1.,120)
    a = np.column_stack((np.full(len(y),2.),y,np.full(len(y),.8)))
    n = np.tile([1.,0.,0.],(len(y),1))
    assert se2_information(a,n)[0]<1e-12
    b = np.column_stack((y,np.full(len(y),2.),np.full(len(y),.8)))
    assert se2_information(np.concatenate((a,b)),np.concatenate((n,np.tile([0.,1.,0.],(len(y),1)))))[0]>.05


def test_view_model_uses_only_qualified_keyframes_and_never_writes_free_space():
    from femto_dev.stage2_observability import LocalizationViewModel
    from femto_dev.navigation import NativeAdapter,depth_surface_samples
    from rgbdnav.contracts import base_from_optical
    grid,_ = free_world()
    grid.time = 1.
    depth = np.full((512,512),2.,np.float32)
    grid.archive = [(0.,0.,0,None,depth)]
    points,normals = depth_surface_samples(depth,grid.camera,base_from_optical(grid.camera),stride=8)
    frame = lambda yaw:SimpleNamespace(sequence=0,time_s=0.,odom_pose=np.array([0.,0.,yaw]),
        points=np.empty((0,3)),cloud=points,normals=normals)
    slam = SimpleNamespace(keyframes=[frame(0.)],source_pose=lambda i,q:q)
    settings = grid.config['development']['stage2_navigation']['localization_views']
    before = grid.free_at.copy(),grid.occupied.copy()
    model = LocalizationViewModel(grid,slam,NativeAdapter(grid.config),settings)
    assert model.available and model.assess(np.zeros(3))['support']<.01
    slam.keyframes.append(frame(np.pi/2))
    model = LocalizationViewModel(grid,slam,NativeAdapter(grid.config),settings)
    assert model.assess(np.array([0.,0.,np.pi/4]))['support']>=settings['minimum_support']
    grid.pose_budget = .03
    assert not LocalizationViewModel(grid,slam,NativeAdapter(grid.config),settings).available
    grid.pose_budget = 0.
    grid.time = 121.
    assert not LocalizationViewModel(grid,slam,NativeAdapter(grid.config),settings).available
    assert np.array_equal(before[0],grid.free_at) and np.array_equal(before[1],grid.occupied)


def test_localization_view_prediction_checks_the_turn_between_two_good_endpoints():
    from femto_dev.stage2_observability import LocalizationViewModel
    model = LocalizationViewModel.__new__(LocalizationViewModel)
    model.available = True
    model.settings = dict(translation_sample_m=.1,yaw_sample_rad=.1)
    model.assess = lambda q:dict(support=0. if .3<q[2]<.6 else 1.)
    assert model.path_support(np.zeros(3),[([0.,.25],.8/.25)])==0.
    assert model.path_support(np.zeros(3),[([0.,-.25],.8/.25)])==1.


def test_exploration_retains_a_localizable_yaw_reserve_instead_of_the_longest_blind_goal(monkeypatch):
    p = Nav3DPolicy(config(),'board')
    p.grid.time = 0.
    p.grid.free_at[:] = 0.
    class Model:
        available = True
        settings = dict(minimum_support=.6)
        def path_support(self,pose,commands,reserve_yaw_rad=0.):
            from rgbdnav.planning import advance
            q = pose.copy()
            for command,duration in commands:q=advance(q,command,duration)
            # Long forward endpoints have no texture or independent plane;
            # the otherwise equally clear side corridor keeps localization.
            return 0. if q[0]>.4 else 1.
    monkeypatch.setattr(p,'_localization_view_model',lambda:Model())
    goal = p._certified_exploration_goal(np.zeros(3))
    assert goal[0]<.4 and abs(goal[1])>.6
    forward = p.exploration_corridors[0]
    assert forward['selected_goal_distance_m']<.4


def test_visibility_gain_and_collision_clearance_do_not_override_a_bad_tracking_prediction(monkeypatch):
    import femto_dev.stage2_views3d as module
    grid,checker = free_world()
    monkeypatch.setattr(module,'potential_visibility',lambda g,q,points:np.ones(len(points),bool))
    model = SimpleNamespace(available=True,settings=dict(minimum_support=.6),path_support=lambda *a:0.)
    planner = ObservationPlanner(grid.config)
    assert planner.select(checker,np.zeros(3),[[.5,0.,1.]],[],lambda *a:True,
                          localization_model=model) is None
    assert planner.last_search['localization_prediction_rejections']>0
    assert planner.last_search['geometric_rejections']==0


def test_a_turn_is_rechecked_at_actual_pose_and_stops_when_tracking_support_changes(monkeypatch):
    p = rotation_view_policy()
    model = SimpleNamespace(available=True,settings=dict(minimum_support=.6),path_support=lambda *a:0.)
    monkeypatch.setattr(p,'_localization_view_model',lambda:model)
    assert p.checker.motion(np.zeros(3),[0.,-.25],.96)
    command = p._execute_observation(SimpleNamespace(time_s=.5),np.array([0.,-.02,-.20]),False)
    assert not command.any() and p.view is None
    assert p.status=='nav3d_observation_predicted_localization_gap_replan'
    assert p.view_total_s==.5


def test_normal_loop_queries_can_pause_and_resume_without_disabling_relocalization(monkeypatch):
    import femto_dev.stage2_slam as module
    slam = Nav3DPolicy(config(),'board').odometry
    calls = []
    slam.keyframes = [None]
    monkeypatch.setattr(slam,'_candidates',lambda *args,**kwargs:[0])
    monkeypatch.setattr(module,'verified_registration',lambda *args:calls.append(True) or None)
    slam.suspend_loop_closure = True
    assert not slam._try_loop(SimpleNamespace(),0) and not calls
    assert slam.deferred_loop_queries == 1 and slam.correction_revision == 0
    # Loss recovery uses geometric candidate registration directly, not this
    # optional normal-loop entry. Its candidate lookup remains available.
    assert slam._candidates(SimpleNamespace(),relocalizing=True) == [0]
    slam.suspend_loop_closure = False
    assert not slam._try_loop(SimpleNamespace(),0) and calls == [True]


def test_remembered_target_is_faced_once_before_the_observation_approach(monkeypatch):
    p = Nav3DPolicy(config(),'board')
    p.settings['face_remembered_target_once'] = True
    p.stage = 2
    p.grid.time = 1.
    p.grid.free_at[:] = 1.
    p.grid.revision += 1
    p.target = SimpleNamespace(complete_anchor=True,fix=dict(time_s=1.,center=np.array([0.,-1.,.8]),normal=np.array([0.,1.])))
    monkeypatch.setattr(p.docking_candidates,'assess',lambda *a:(
        dict(status='pending_depth_evidence',source_sequence=0),np.array([0.,-1.,-np.pi/2])))
    def route(checker,start,goal,**kwargs):
        end = start.copy()
        end[:2] += .09*np.array([np.cos(start[2]),np.sin(start[2])])
        return dict(path=[start.tolist(),end.tolist()],commands=[[.12,0.]],complete=False,
                    progress_m=.09,map_revision=p.grid.revision,blocker=None)
    monkeypatch.setattr(p.body_planner,'route',route)
    command = p._travel(SimpleNamespace(time_s=1.),np.zeros(3),True)
    assert command[0]==0 and command[1]<0 and p.status=='nav3d_face_remembered_target_for_reobservation'
    assert not p.initial_target_view_prepared and p._gate(np.zeros(3),command)
    pose = np.array([0.,0.,-np.pi/2])
    p.grid.current_pose = pose.copy()
    p.grid.revision += 1
    command = p._travel(SimpleNamespace(time_s=1.1),pose,True)
    assert p.initial_target_view_prepared and command[0]>0


def test_pose_graph_closes_a_drifting_square_with_the_origin_fixed():
    graph = PoseGraph(config()['development']['stage2_navigation']['slam'])
    poses = [np.array(q,float) for q in [[0,0,0],[1.05,0,0],[1.05,1.05,0],[.05,1.05,0],[.1,.1,0]]]
    for i,pose in enumerate(poses):
        graph.add_node(pose)
        if i:
            graph.add_edge(i-1,i,relative(poses[i-1],pose))
    graph.add_edge(0,4,np.zeros(3),loop=True)
    assert graph.optimize()
    assert np.array_equal(graph.nodes[0],np.zeros(3))
    assert np.linalg.norm(graph.nodes[-1][:2]) < .03
    assert graph.last_optimization['residual_after'] < graph.last_optimization['residual_before']


def test_inconsistent_loop_is_rejected_without_replacing_graph_poses():
    graph = PoseGraph(config()['development']['stage2_navigation']['slam'])
    graph.add_node([0,0,0])
    graph.add_node([1,0,0])
    graph.add_edge(0,1,[1,0,0])
    graph.add_edge(0,1,[9,0,0],loop=True)
    before = np.asarray(graph.nodes).copy()
    assert not graph.optimize()
    assert np.array_equal(before,graph.nodes)


def test_loop_registration_requires_both_features_and_measured_depth():
    rng = np.random.default_rng(3)
    points = rng.uniform([.3,-.6,.2],[1.7,.6,1.],(150,3))
    descriptors = rng.integers(0,256,(150,32),np.uint8)
    yaw = .15
    rotation = np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
    current = points.copy()
    current[:,:2] = points[:,:2]@rotation.T+[.08,-.03]
    normals = rng.normal(size=points.shape)
    normals /= np.linalg.norm(normals,axis=1)[:,None]
    a = Keyframe(0,0.,np.zeros(3),np.zeros(3),points,descriptors,points,normals)
    b = Keyframe(100,10.,np.zeros(3),np.zeros(3),current,descriptors.copy(),current,normals)
    settings = config()['development']['stage2_navigation']['slam']
    result = verified_registration(a,b,settings)
    assert result is not None
    assert np.allclose(compose([.08,-.03,yaw],result[0]),np.zeros(3),atol=1e-6)
    b.cloud = b.cloud+[0,0,.3]
    assert verified_registration(a,b,settings) is None


def target_at(policy, x=.9):
    surface = np.array([x+.2775+.12,0.,.82])
    policy.target.fix = dict(center=surface+[.1,0.,.05],surface=surface,normal=np.array([-1.,0.]),
        sequence=0,time_s=0.,finite_surface_validated=True,finite_edge_tangent_interval_m=[-.4,.4])
    policy.target.complete_anchor = True


def test_multiple_candidates_reject_whole_body_collisions_and_retain_unknown_state():
    p = Nav3DPolicy(config(),'board')
    p.grid.time = 0.
    target_at(p)
    assessment,_ = p.docking_candidates.assess(p.target,p.checker,np.zeros(3))
    assert assessment['status'] == 'pending_depth_evidence'
    assert len(p.docking_candidates.last) > 1
    p.grid.free_at[:] = 0.
    p.grid.revision += 1
    assessment,_ = p.docking_candidates.assess(p.target,p.checker,np.zeros(3))
    assert assessment['status'] == 'certified_endpoint'
    obstacle(p.grid,[1.1,0.,.15])
    assessment,_ = p.docking_candidates.assess(p.target,p.checker,np.zeros(3))
    assert assessment['status'] == 'rejected_obstacle'


def test_graph_correction_reanchors_surface_without_refreshing_semantics():
    p = Nav3DPolicy(config(),'board')
    target_at(p)
    t = p.target
    t.source_pose = np.zeros(3)
    t.source_anchor = 0
    t.source_fix = deepcopy(t.fix)
    t.source_endpoints = np.array([[1.2975,-.4,.82],[1.2975,.4,.82]])
    t.slam = SimpleNamespace(source_pose=lambda anchor,pose:np.array([.2,.1,.2]))
    t.reanchor()
    assert t.fix['sequence'] == 0 and t.fix['time_s'] == 0.
    assert not np.allclose(t.fix['surface'],t.source_fix['surface'])
    assert np.isclose(np.linalg.norm(t.fix['normal']),1.)


def test_no_reverse_command_is_available_and_original_prior_is_fixed():
    p = Nav3DPolicy(config(),'board')
    assert not p._gate(np.zeros(3),[-.01,0.])
    p.checker.anchor = np.zeros(3)
    original = p.checker.anchor.copy()
    p.grid.current_pose = np.array([.3,0.,0.])
    assert np.array_equal(p.checker.anchor,original)
    assert not np.isfinite(p.grid.free_at).any()


def test_new_policy_preserves_map_and_slam_across_confirmed_goal_switch():
    p = Nav3DPolicy(config(),'board')
    grid,slam = p.grid,p.odometry
    p.checker.anchor = np.array([.1,.2,0.])
    p.start_prior_anchor = p.checker.anchor.copy()
    p.terminal = True
    p.status = 'arrived_rgbd_confirmed'
    p.set_goal('sink')
    assert p.grid is grid and p.odometry is slam and p.stage == 2
    assert np.array_equal(p.checker.anchor,[.1,.2,0.])
    assert type(p.target).__name__ == 'AnchoredSurfaceTracker'


def test_zero_progress_timeout_is_independent_of_status_label_changes(monkeypatch):
    p = Nav3DPolicy(config(),'board')
    p.stage = 2
    p.last_progress_s = 0.
    p.last_progress_pose = np.zeros(3)
    command = p._travel(SimpleNamespace(time_s=51.),np.zeros(3),True)
    assert not command.any() and p.terminal and p.status == 'nav3d_no_translation_progress'


def test_loop_rebuild_uses_original_measurement_times_and_corrected_source_poses(monkeypatch):
    grid,_ = free_world()
    grid.sources = [DepthSource(2.,20,0,np.zeros(3),np.ones((2,2),np.float32))]
    grid.slam = SimpleNamespace(correction_revision=1,anchor_id=1,
        source_pose=lambda anchor,pose:pose+np.array([.2,0.,0.]))
    calls = []
    def integrate(frame,pose):
        calls.append((frame.time_s,frame.sequence,pose.copy()))
        grid.time = frame.time_s
        return {}
    monkeypatch.setattr(grid,'_integrate_measured',integrate)
    grid.integrate(SimpleNamespace(time_s=3.,sequence=30,depth_m=np.ones((2,2),np.float32)),np.zeros(3))
    assert calls[0][0:2] == (2.,20)
    assert np.allclose(calls[0][2],[.2,0.,0.])
    assert calls[1][0:2] == (3.,30)
    assert grid.rebuilt_this_frame and grid.geometry_epoch == 1
    assert not grid.fine_free


def test_obstacle_clearing_requires_distinct_repeated_full_volume_proofs(monkeypatch):
    from femto_dev.three_stage import StaticVisibilityMap
    grid,_ = free_world()
    index = (10,10,3)
    grid.occupied[index] = True
    grid.free_at.fill(-np.inf)
    def integrate(self,frame,pose):
        self.time = frame.time_s
        self.free_at[index] = np.float32(frame.time_s)
        self.revision += 1
        return {}
    monkeypatch.setattr(StaticVisibilityMap,'integrate',integrate)
    depth = np.full((512,512),np.nan,np.float32)
    for i,t in enumerate([0.,.1,.2,.3,.4]):
        grid._integrate_measured(SimpleNamespace(sequence=i,time_s=t,depth_m=depth),np.zeros(3))
        assert grid.occupied[index]
    grid._integrate_measured(SimpleNamespace(sequence=5,time_s=.6,depth_m=depth),np.zeros(3))
    assert not grid.occupied[index]


def mocked_sensor_policy(monkeypatch):
    from femto_dev.navigation import NativeFrame
    p = Nav3DPolicy(config(),'board')
    p.stage = 2
    order = []
    tracking = SimpleNamespace(pose=np.zeros(3),tracked=True,reason='test_measured',inliers=50,depth_residual_m=0.)
    p.odometry = SimpleNamespace(step=lambda frame:order.append('localize') or tracking,
        relocalized=False,keyframes=[],loss_since=None,diagnostics=lambda:{})
    monkeypatch.setattr(p.adapter,'aligned_depth_grid',lambda frame:frame)
    monkeypatch.setattr(p.coverage,'update',lambda *args:None)
    def integrate(frame,pose):
        order.append('map')
        p.grid.current_pose = pose.copy()
        p.grid.time = frame.time_s
    monkeypatch.setattr(p.grid,'integrate',integrate)
    p.native_detector = SimpleNamespace(detect=lambda *args:order.append('detect') or [])
    monkeypatch.setattr(p.target,'update_native',lambda *args:order.append('target_update'))
    monkeypatch.setattr(p,'_travel',lambda *args:order.append('decide') or np.array([.01,0.]))
    monkeypatch.setattr(p,'_lease_safe',lambda *args:order.append('lease') or True)
    frame = NativeFrame(np.zeros((720,1280,3),np.uint8),np.ones((512,512),np.float32),0.,0.,0.,0)
    return p,frame,order,tracking


def test_control_loop_uses_current_semantics_before_deciding_and_leases_afterward(monkeypatch):
    p,frame,order,_ = mocked_sensor_policy(monkeypatch)
    result = p.step_native(frame)
    assert order == ['localize','map','detect','target_update','decide','lease']
    assert result['command_vw'][0] > 0


def test_graph_geometry_change_cancels_pending_route_and_stops_before_replanning(monkeypatch):
    p,frame,order,_ = mocked_sensor_policy(monkeypatch)
    p.grid.geometry_epoch += 1
    p.route = {'path':[[0,0,0],[1,0,0]]}
    p.view = {'stale':True,'started':-1.}
    result = p.step_native(frame)
    assert result['command_vw'] == [0.,0.]
    assert p.route is None and p.view is None and 'decide' not in order


def test_rebuilt_map_revalidates_a_stopped_view_without_renewing_its_motion_budget(monkeypatch):
    p,frame,order,_ = mocked_sensor_policy(monkeypatch)
    p.grid.free_at[:] = 0.
    p.grid.revision += 1
    p.grid.geometry_epoch += 1
    state = dict(started=-2.,mode='observe',until=-.1,observed_sequences=[7,8])
    p.view = state
    result = p.step_native(frame)
    assert result['command_vw'] == [0.,0.] and 'decide' not in order
    assert p.view is state and p.view['observed_sequences'] == []
    assert p.view['started'] == -2. and p.view_total_s == 0.
    assert p.view['until'] == frame.time_s+p.settings['views']['hold_s']
    assert p.view['geometry_revalidated_hold']


def test_tracking_loss_never_emits_a_saved_motion_command(monkeypatch):
    p,frame,order,tracking = mocked_sensor_policy(monkeypatch)
    tracking.tracked = False
    result = p.step_native(frame)
    assert result['command_vw'] == [0.,0.] and order == ['localize']


def test_reopened_session_does_not_restore_localization_or_semantic_confirmation(tmp_path):
    p = Nav3DPolicy(config(),'board')
    key = Keyframe(0,0.,np.zeros(3),np.zeros(3),np.zeros((0,3)),None,np.zeros((0,3)),np.zeros((0,3)))
    p.odometry.keyframes = [key]
    p.odometry.graph.add_node(np.zeros(3))
    p.grid.time = 1.
    p.prior_source = (0,np.zeros(3))
    folder = tmp_path/'session'
    p.save_session(folder)
    restored = Nav3DPolicy(config(),'board')
    restored.restore_session(folder)
    assert restored.odometry.localization_required
    assert restored.target.fix is None and not restored.target.complete_anchor
    assert restored.stage == 2 and not np.isfinite(restored.grid.free_at).any()


def test_saved_session_rejects_a_different_camera_calibration(tmp_path):
    p = Nav3DPolicy(config(),'board')
    p.grid.time = 1.
    folder = tmp_path/'session'
    p.save_session(folder)
    changed = config()
    changed['camera']['mount_position_base_m'][0] += .01
    restored = Nav3DPolicy(changed,'board')
    import pytest
    with pytest.raises(ValueError,match='calibration'):
        restored.restore_session(folder)


def test_sparse_rectangle_filters_are_identical_to_direct_full_box_depth_proofs():
    from femto_dev.stage2_evidence import SparseRectangleProofCache
    from femto_dev.three_stage import measured_box_proof
    c = config()
    rng = np.random.default_rng(19)
    points = rng.uniform([-.7,-.7,.25],[.7,.7,2.7],(700,3))
    cache = SparseRectangleProofCache()
    for sequence in range(3):
        depth = rng.uniform(.3,2.88,(512,512)).astype(np.float32)
        depth[rng.random(depth.shape) < .02] = np.nan
        for xy,z in [(.0125,.025),(.05,.05)]:
            expected = measured_box_proof(points,np.eye(4),depth,c['camera'],c['mapping'],xy,z)
            actual = cache.proof(points,np.eye(4),depth,c['camera'],c['mapping'],xy,z,sequence)
            assert np.array_equal(expected,actual)
    assert cache.hits > 0 and cache.misses > 0


def test_nav3d_receiver_accepts_new_revision_and_preserves_expiry_and_epoch_checks(monkeypatch):
    from femto_dev.stage2_nav3d import Nav3DReceiver
    p,frame,_,_ = mocked_sensor_policy(monkeypatch)
    packet = p.step_native(frame)
    receiver = Nav3DReceiver(p.config,p.epoch)
    assert receiver.offer(packet,0.)
    assert not receiver.offer(packet,0.)  # duplicate cannot renew a lease
    fresh = dict(packet,observation_time_s=.1)
    assert not receiver.offer(dict(fresh,epoch='wrong'),.1)
    assert not receiver.offer(dict(fresh,method_revision='rgbd-femto-dev-v1'),.1)
    assert not receiver.offer(dict(fresh,policy_revision='other'),.1)
    assert not receiver.offer(dict(fresh,stage=1,command_vw=[.01,0.]),.1)
    assert not receiver.offer(dict(fresh,stage=2,command_vw=[-.01,0.]),.1)
    assert not receiver.offer(dict(fresh,stage=2,command_vw=[.13,0.]),.1)
    assert not receiver.offer(dict(fresh,stage=3,command_vw=[0.,.41]),.1)
    assert receiver.offer(fresh,.1)
    assert not receiver.lease.command(.31).any()


def test_measured_fine_volume_can_cross_a_rejected_coarse_column_barrier():
    from rgbdnav.contracts import base_from_optical
    from femto_dev.stage2_routes import grid_route
    grid,checker = free_world()
    grid.current_pose = np.zeros(3)
    grid.time = .3
    wall_x = grid.cells(np.array([.4,0.]))[0]
    z = np.argmin(abs(grid.z-.7))
    grid.free_at[wall_x,:,z] = -np.inf
    camera_from_map = np.linalg.inv(base_from_optical(grid.camera))
    depth = np.full((512,512),2.8,np.float32)
    grid.archive = [(0.,0.,0,camera_from_map,depth),(.3,0.,1,camera_from_map,depth.copy())]
    grid.revision += 1
    goal = np.array([.65,0.,0.])
    old = grid_route(grid,None,np.zeros(3),goal)
    assert not old['complete']
    new = BodyLatticePlanner(grid.config).route(checker,np.zeros(3),goal)
    assert new['complete'] and new['commands']
    assert grid.fine_queries > 0 and not np.isfinite(grid.free_at[wall_x,:,z]).any()


def test_batch_braking_diagnostics_keep_the_failed_volume_after_a_later_valid_sample():
    grid,checker = free_world()
    obstacle(grid,[.05,0.,.9])
    valid = checker.batch_poses([[0.,0.,0.],[1.,1.,0.]])
    assert np.array_equal(valid,[False,True])
    report = checker.diagnostic()
    assert not report['valid'] and report['occupied_xyz_count'] > 0


def test_active_observation_cannot_overrun_the_total_observation_budget():
    p = Nav3DPolicy(config(),'board')
    p.view_total_s = 44.
    p.view = dict(started=0.,probes=[],initial_free=[],predicted_gain=1.,observed_sequences=[])
    command = p._execute_observation(SimpleNamespace(time_s=1.),np.zeros(3),True)
    assert not command.any() and p.view is None
    assert p.stage2_failure == 'nav3d_observation_total_budget_exhausted'


def test_relocalization_jump_does_not_count_as_translation_progress(monkeypatch):
    p,frame,_,tracking = mocked_sensor_policy(monkeypatch)
    p.last_progress_pose = np.zeros(3)
    p.last_progress_s = -4.
    p.odometry.relocalized = True
    tracking.pose = np.array([.5,0.,0.])
    result = p.step_native(frame)
    assert result['command_vw'] == [0.,0.]
    assert np.array_equal(p.last_progress_pose,[.5,0.,0.]) and p.last_progress_s == -4.


# Goal-volume and bounded-search coverage regressions.
import femto_dev.stage2_views3d as views
import femto_dev.stage2_nav3d as nav

def pending_endpoint_policy(monkeypatch,old_empty=False,route=None):
    p=Nav3DPolicy(config(),'board');p.grid.time=1.;p.goal_assessment=dict(status='pending_depth_evidence',
        missing_volume=dict(missing_xyz=[[.75,0.,.075],[.80,0.,.075]],missing_xyz_count=2))
    p.blocker=route
    if old_empty:p.require_lateral_baseline=True;p.unproductive_probes=np.empty((0,3))
    captured=[]
    def select(checker,pose,probes,*args,**kwargs):
        captured.append(np.asarray(probes).copy());p.observation_planner.last_search=dict(reason='test_stop');return None
    monkeypatch.setattr(p.observation_planner,'select',select)
    monkeypatch.setattr(p,'_localization_view_model',lambda:None)
    return p,captured

def test_docking_missing_volume_is_used_without_route_blocker(monkeypatch):
    p,captured=pending_endpoint_policy(monkeypatch);before=p.grid.free_at.copy()
    assert not p._begin_observation(SimpleNamespace(time_s=1.),np.zeros(3),True,None,'route_evidence_boundary').any()
    assert np.array_equal(captured[0],[[.75,0.,.075],[.80,0.,.075]])
    assert p.blocker['observation_volume_source']=='actual_docking_endpoint_query'
    assert np.array_equal(before,p.grid.free_at) and not p.grid.occupied.any()

def test_empty_previous_observation_cannot_hide_new_endpoint_missing_volume(monkeypatch):
    p,captured=pending_endpoint_policy(monkeypatch,old_empty=True)
    p._begin_observation(SimpleNamespace(time_s=1.),np.zeros(3),True,None,'measured_view_requires_lateral_baseline')
    assert len(captured[0])==2 and (captured[0][:,2]==.075).all()

def test_route_and_endpoint_unknown_volume_both_reach_observation_ranking(monkeypatch):
    p,captured=pending_endpoint_policy(monkeypatch,route=dict(missing_xyz=[[.5,.1,1.]],missing_xyz_count=1))
    p._begin_observation(SimpleNamespace(time_s=1.),np.zeros(3),True,None,'local_body_sweep_blocked')
    assert len(captured[0])==3 and {tuple(q) for q in captured[0]}=={(.5,.1,1.),(.75,0.,.075),(.80,0.,.075)}

def test_observation_endpoint_inputs_still_filter_measured_free_and_obstacles(monkeypatch):
    p,captured=pending_endpoint_policy(monkeypatch)
    a,b=np.asarray(p.goal_assessment['missing_volume']['missing_xyz'])
    ij=p.grid.cells(a[:2]);z=int((a[2]-p.grid.p['z_min_m'])/p.grid.z_resolution)
    p.grid.occupied[*ij,z]=True
    ij=p.grid.cells(b[:2]);p.grid.free_at[*ij,z]=1.;p.grid.revision+=1
    p._begin_observation(SimpleNamespace(time_s=1.),np.zeros(3),True,None,'endpoint_unknown')
    assert captured[0].size==0 and p.grid.occupied.any()

def setup_fair_view_search(monkeypatch):
    g,checker=free_world();s=g.config['development']['stage2_navigation']['views']
    s.update(fair_search_across_stopped_frames=True,maximum_path_checks=1,soft_search_budget_s=30.,
        preturn_angles_rad=[],translation_durations_s=[],angles_rad=[.24,-.24],context_gain_weight=0.,measured_return_support=False)
    monkeypatch.setattr(views,'potential_visibility',lambda grid,q,points:np.ones(len(points),bool))
    return g,checker,ObservationPlanner(g.config)

def test_short_search_budget_checks_a_different_hypothesis_on_next_stopped_frame(monkeypatch):
    g,checker,planner=setup_fair_view_search(monkeypatch);calls=[]
    def motion(pose,command,duration):calls.append(command[1]);return command[1]<0
    monkeypatch.setattr(checker,'motion',motion)
    assert planner.select(checker,np.zeros(3),[[.5,0.,1.]],[],lambda *a:True) is None
    assert calls==[.25]
    # New frame/revision never reuses failed or successful motion authority.
    g.revision+=1
    result=planner.select(checker,np.zeros(3),[[.5,0.,1.]],[],lambda *a:True)
    assert result is not None and result['commands'][0]['vw'][1]<0 and calls[-1]<0
    assert planner.last_search['fair_search_order_only']

def test_search_order_memory_never_reuses_a_previous_motion_or_lease_certificate(monkeypatch):
    g,checker,planner=setup_fair_view_search(monkeypatch);calls=[]
    monkeypatch.setattr(checker,'motion',lambda *a:calls.append(a) or True)
    assert planner.select(checker,np.zeros(3),[[.5,0.,1.]],[],lambda *a:True) is not None
    g.revision+=1;before=len(calls)
    assert planner.select(checker,np.zeros(3),[[.5,0.,1.]],[],lambda *a:False) is None
    assert len(calls)>before and planner.last_search['lease_rejections']>0

def test_corridor_heading_coverage_rotates_after_a_soft_budget_cutoff(monkeypatch):
    p=Nav3DPolicy(config(),'board');s=p.settings['exploration_corridors']
    s.update(angles_rad=[0.,.5,1.,-.5],maximum_distance_m=.4,soft_search_budget_s=1.5,fair_heading_search=True)
    monkeypatch.setattr(p.checker,'motion',lambda *a:True);monkeypatch.setattr(p,'_localization_view_model',lambda:None)
    clock=iter(np.arange(0.,100.,.5));monkeypatch.setattr(nav.time,'monotonic',lambda:next(clock))
    p._certified_exploration_goal(np.zeros(3));first=[r['turn_rad'] for r in p.exploration_corridors]
    p.exploration_departure=None;p._certified_exploration_goal(np.zeros(3));second=[r['turn_rad'] for r in p.exploration_corridors]
    assert first==[0.,.5,1.] and -.5 in second

def test_exploration_penalizes_returning_to_a_previously_measured_position(monkeypatch):
    p=Nav3DPolicy(config(),'board');s=p.settings['exploration_corridors']
    s.update(angles_rad=[0.,np.pi/2],maximum_distance_m=.4,soft_search_budget_s=30.,
        visited_position_penalty_m=.3,visited_position_radius_m=.25)
    p.grid.sources=[DepthSource(0.,0,0,np.array([.34,0.,0.]),np.zeros((1,1),np.float32))]
    monkeypatch.setattr(p.odometry,'source_pose',lambda anchor,pose:pose)
    monkeypatch.setattr(p.checker,'motion',lambda *a:True);monkeypatch.setattr(p,'_localization_view_model',lambda:None)
    goal=p._certified_exploration_goal(np.zeros(3))
    assert goal[1]>.3 and abs(goal[0])<1e-8
    assert p.exploration_corridors[0]['revisit_penalty_m']>0


def test_unknown_endpoint_does_not_veto_a_certified_target_prefix_after_zero_gain_view(monkeypatch):
    g,checker=free_world();g.time=1.;g.free_at[:]=1.;g.current_pose=np.zeros(3);g.revision+=1
    point=np.array([1.15,0.,.15]);ij=g.cells(point[:2]);z=np.argmin(abs(g.z-point[2]));g.free_at[*ij,z]=-np.inf;g.revision+=1
    p=Nav3DPolicy(g.config,'board');p.stage=2;p.grid,p.checker=g,checker
    p.settings['approach_pending_endpoint_with_certified_prefix']=True
    p.require_lateral_baseline=True
    p.target=SimpleNamespace(complete_anchor=True,fix=dict(time_s=1.,normal=np.array([1.,0.])))
    goal=np.array([.9,0.,0.]);report=checker.assess(goal)
    assert not report['valid'] and not len(report['occupied_xyz'])
    monkeypatch.setattr(p.docking_candidates,'assess',lambda *a:(
        dict(status='pending_depth_evidence',missing_volume=checker.diagnostic(report)),goal.copy()))
    goals=[]
    def route(checker,start,target,**kwargs):
        goals.append(target.copy())
        return dict(path=[start.tolist(),[.09,0.,0.]],commands=[[.12,0.]],complete=False,
            progress_m=.09,map_revision=g.revision,blocker=checker.diagnostic(report))
    monkeypatch.setattr(p.body_planner,'route',route)
    monkeypatch.setattr(p,'_begin_observation',lambda *a,**k:(_ for _ in ()).throw(AssertionError('safe task prefix discarded')))
    command=p._travel(SimpleNamespace(time_s=1.),np.zeros(3),True)
    assert command[0]>0 and p._gate(np.zeros(3),command) and p.stage==2
    assert np.array_equal(goals[0],goal) and p.status=='nav3d_target_pending_evidence_approach'


def test_pending_target_cannot_authorize_unknown_prefix_or_stage3_handover(monkeypatch):
    p=Nav3DPolicy(config(),'board');p.stage=2;p.grid.time=1.;p.grid.revision+=1
    p.settings['approach_pending_endpoint_with_certified_prefix']=True
    p.target=SimpleNamespace(complete_anchor=True,fix=dict(time_s=1.,normal=np.array([1.,0.])))
    goal=np.array([.2,0.,0.]);report=p.checker.assess(goal)
    monkeypatch.setattr(p.docking_candidates,'assess',lambda *a:(
        dict(status='pending_depth_evidence',missing_volume=p.checker.diagnostic(report)),goal.copy()))
    monkeypatch.setattr(p.body_planner,'route',lambda *a,**k:dict(path=[],commands=[],complete=False,
        progress_m=0.,map_revision=p.grid.revision,blocker=p.checker.diagnostic(report)))
    calls=[];monkeypatch.setattr(p,'_begin_observation',lambda *a,**k:calls.append(a[-1]) or np.zeros(2))
    before=p.grid.free_at.copy();command=p._travel(SimpleNamespace(time_s=1.),np.zeros(3),True)
    assert not command.any() and p.stage==2 and calls==['route_evidence_boundary']
    assert np.array_equal(before,p.grid.free_at)


def identity_options_tracker():
    tracker=Nav3DPolicy(config(),'board').target
    tracker.config['development']['stage2_navigation']['target_identity']={'retain_confirmed_identity':True}
    tracker.config['perception'].update(confirmation_observations=2,confirmation_span_s=.8,max_age_s=1.)
    tracker.fix=dict(center=np.array([-.580878,-1.708751,.87198]),
        surface=np.array([-.324472,-1.594728,.83376]),normal=np.array([.913726,.406332]),
        time_s=46.,sequence=460)
    tracker.complete_anchor=True;tracker.observations=[(450,45.),(460,46.)]
    def option(center,surface,cropped,score):
        return dict(center=np.asarray(center),surface=np.asarray(surface),normal=tracker.fix['normal'].copy(),
                    cropped=cropped,score=score,quality=1.)
    associated=option(tracker.fix['center'],tracker.fix['surface'],True,.89)
    unrelated=option([-2.073872,-2.452701,.749833],[-1.94426,-2.395312,.732543],False,.46)
    return tracker,associated,unrelated


def test_identity_match_precedes_docking_occupancy_ranking():
    tracker,associated,unrelated=identity_options_tracker()
    tracker.endpoint_obstacle_count=lambda goal:50 if goal[0]>-1 else 0
    selected=tracker._select_surface_option([unrelated,associated],SimpleNamespace(time_s=48.,sequence=480))
    assert selected is associated and selected['endpoint_occupied_voxels_at_observation']==50
    assert tracker.rejected_identity_candidates==1


def test_incompatible_target_does_not_refresh_or_replace_confirmed_track():
    tracker,associated,unrelated=identity_options_tracker();old=deepcopy(tracker.fix)
    assert tracker.confirmed(46.)
    assert tracker._select_surface_option([unrelated],SimpleNamespace(time_s=48.,sequence=480)) is None
    assert tracker.fix['time_s']==old['time_s'] and tracker.fix['sequence']==460
    assert np.array_equal(tracker.fix['center'],old['center']) and not tracker.confirmed(48.)
    assert not tracker.last_identity_rejection['confirmation_refreshed']
    # A nearby object with an incompatible support normal is also a different
    # association, even when centre distance alone would pass.
    changed=deepcopy(associated);changed['normal']=np.array([-.406332,.913726])
    assert tracker._select_surface_option([changed],SimpleNamespace(time_s=48.5,sequence=485)) is None


def test_expired_identity_memory_can_acquire_a_new_geometric_candidate():
    tracker,associated,unrelated=identity_options_tracker()
    lifetime=tracker.config['development']['stage2_navigation']['docking']['target_memory_s']
    assert tracker._select_surface_option([unrelated],SimpleNamespace(time_s=46.+lifetime+.1,sequence=1200)) is unrelated


def test_unconfirmed_bootstrap_candidate_is_not_permanently_locked():
    tracker,associated,unrelated=identity_options_tracker();tracker.complete_anchor=False
    assert tracker._select_surface_option([unrelated],SimpleNamespace(time_s=48.,sequence=480)) is unrelated


def test_side_on_approach_uses_a_normal_aligned_entry_goal_without_free_map_writes():
    p=Nav3DPolicy(config(),'board');goal=np.array([.5,0.,0.]);before=p.grid.free_at.copy()
    entry,ready=p._target_approach_goal(np.array([0.,.25,np.pi/2]),goal)
    assert not ready and np.allclose(entry,[.1,0.,0.])
    assert not p.approach_corridor_diagnostics['motion_authority'] and np.array_equal(before,p.grid.free_at)


def test_aligned_corridor_can_approach_unknown_endpoint_but_lateral_excursion_resets_entry():
    p=Nav3DPolicy(config(),'board');goal=np.array([.9,0.,0.])
    selected,ready=p._target_approach_goal(np.zeros(3),goal)
    assert ready and np.array_equal(selected,goal)
    selected,ready=p._target_approach_goal(np.array([0.,.2,0.]),goal)
    assert not ready and np.allclose(selected,[.5,0.,0.])


def test_nearby_certified_endpoint_cannot_handover_before_approach_alignment(monkeypatch):
    g,checker=free_world();g.time=1.;g.free_at[:]=1.;g.revision+=1
    pose=np.array([0.,.15,np.pi/2]);g.current_pose=pose.copy()
    p=Nav3DPolicy(g.config,'board');p.stage=2;p.grid,p.checker=g,checker
    p.close['approach_handover_m']=1.
    p.target=SimpleNamespace(complete_anchor=True,fix=dict(time_s=1.,normal=np.array([-1.,0.])))
    goal=np.zeros(3)
    monkeypatch.setattr(p.docking_candidates,'assess',lambda *a:(dict(status='certified_endpoint',goal_se2=goal.tolist()),goal.copy()))
    requested=[]
    def route(checker,start,target,**kwargs):
        requested.append(target.copy())
        return dict(path=[start.tolist(),target.tolist()],commands=[[.12,0.]],complete=True,
                    progress_m=.4,map_revision=g.revision,blocker=None)
    monkeypatch.setattr(p.body_planner,'route',route)
    command=p._travel(SimpleNamespace(time_s=1.),pose,True)
    assert p.stage==2 and not p.approach_corridor_prepared
    if requested:
        assert np.allclose(requested[0],[-.4,0.,0.])
        assert p.action_audit['planning_goal_route_certified'] and not p.action_audit['route_certified']
    else:
        assert p.status=='nav3d_certified_entry_heading_prefix' and command[0]==0 and p._gate(pose,command)


def test_recorded_entry_route_is_not_a_docking_route_certificate(tmp_path):
    from femto_dev.stage2_nav3d_recording import save_map_snapshot
    p=Nav3DPolicy(config(),'board');p.grid.time=1.;p.grid.free_at[:]=1.;p.grid.revision+=1
    real_goal=np.array([.5,0.,0.]);entry=np.array([.1,0.,0.])
    p.goal_assessment=dict(status='certified_endpoint',goal_se2=real_goal.tolist())
    p.route=dict(complete=True,map_revision=p.grid.revision,path=[[0.,0.,0.],entry.tolist()])
    p.route_goal=entry.copy();path=tmp_path/'entry.npz';save_map_snapshot(p,path,0)
    with np.load(path,allow_pickle=False) as saved:
        assert saved['planning_goal_route_certified'] and not saved['goal_route_certified']
    p.route_goal=real_goal.copy();p.route['path'][-1]=real_goal.tolist();path=tmp_path/'dock.npz';save_map_snapshot(p,path,1)
    with np.load(path,allow_pickle=False) as saved:
        assert saved['goal_endpoint_certified'] and saved['goal_route_certified']


def test_coarse_completion_tolerances_cannot_be_looser_than_entry_readiness(tmp_path):
    import json,pytest
    from pathlib import Path
    original=json.loads((Path(__file__).resolve().parents[1]/'config/femto_stage2_nav3d_v4.json').read_text())
    original['target_approach_corridor']['enabled']=True
    for xy,yaw in [(.06,.08),(.05,.12)]:
        settings=deepcopy(original);settings['search'].update(goal_position_tolerance_m=xy,goal_yaw_tolerance_rad=yaw)
        path=tmp_path/'incompatible_entry.json';path.write_text(json.dumps(settings))
        with pytest.raises(ValueError,match='Coarse goal completion'):
            load_nav3d(path)


def test_near_entry_coarse_search_still_guides_remaining_orientation(monkeypatch):
    g,checker=free_world();g.time=1.;g.free_at[:]=1.;g.revision+=1
    pose=np.array([-.44,0.,.1]);g.current_pose=pose.copy()
    p=Nav3DPolicy(g.config,'board');p.stage=2;p.grid,p.checker=g,checker
    p.target=SimpleNamespace(complete_anchor=True,fix=dict(time_s=1.,normal=np.array([-1.,0.])))
    goal=np.zeros(3)
    monkeypatch.setattr(p.docking_candidates,'assess',lambda *a:(dict(status='certified_endpoint',goal_se2=goal.tolist()),goal.copy()))
    monkeypatch.setattr(p,'_begin_observation',lambda *a,**k:(_ for _ in ()).throw(AssertionError('unfinished entry treated as evidence loss')))
    assert not p._target_approach_goal(pose,goal)[1]
    command=p._travel(SimpleNamespace(time_s=1.),pose,True)
    assert command.any() and p._gate(pose,command) and p.stage==2
    # Heading may now use its independently certified stationary prefix,
    # instead of constructing another XY entry route.
    assert abs(advance(pose,command,.4)[2]) < abs(pose[2])
    assert p._target_approach_goal(advance(pose,command,.4),goal)[1]


def test_native_bootstrap_does_not_start_before_actual_app_ready(tmp_path,monkeypatch):
    import importlib.util
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'scripts/launch_femto_nav3d.py'
    spec=importlib.util.spec_from_file_location('launch_nav3d_bootstrap_test',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    log=tmp_path/'isaac.log';receipt=tmp_path/'bootstrap.json';sent=[]
    class Connection:
        def __enter__(self):return self
        def __exit__(self,*args):return False
        def settimeout(self,value):pass
        def sendall(self,data):sent.append(data)
        def shutdown(self,how):pass
        def recv(self,maximum):
            if not getattr(self,'done',False):self.done=True;return b'{"status":"ok","output":""}'
            return b''
    monkeypatch.setattr(module.socket,'create_connection',lambda *a,**k:Connection())
    log.write_text('[20.305s] [ext: isaacsim.exp.full-6.1.0] startup\n')
    assert module.bootstrap_after_app_ready(log,19683,'owned_native_startup',receipt) is None
    assert not sent and not receipt.exists()
    log.write_text(log.read_text()+'[69.000s] app ready\n')
    assert module.bootstrap_after_app_ready(log,19683,'owned_native_startup',receipt) is not None
    assert sent==[b'owned_native_startup'] and receipt.read_text()=='{"status":"ok","output":""}'


def test_goal_relative_keys_preserve_near_goal_orientation_across_world_rotations():
    from rgbdnav.planning import wrap
    for yaw in [.095,1.18,np.pi-.05]:
        g,checker=free_world()
        start=np.array([-.04*np.cos(yaw),-.04*np.sin(yaw),wrap(yaw+.1)])
        g.current_pose=start.copy()
        route=BodyLatticePlanner(g.config).route(checker,start,np.array([0.,0.,yaw]),require_yaw=True)
        assert route['complete'] and route['commands']
        last=np.asarray(route['path'][-1])
        assert np.linalg.norm(last[:2])<=.05 and abs(wrap(last[2]-yaw))<=.08


def test_goal_key_cell_must_fit_inside_completion_region(tmp_path):
    import json,pytest
    from pathlib import Path
    settings=json.loads((Path(__file__).resolve().parents[1]/'config/femto_stage2_nav3d_v4.json').read_text())
    for key,value in [('yaw_key_rad',.3),('xy_key_m',.10)]:
        invalid=deepcopy(settings);invalid['search'][key]=value
        path=tmp_path/'overlarge_state_key.json';path.write_text(json.dumps(invalid))
        with pytest.raises(ValueError,match='State quantization'):
            load_nav3d(path)


def test_entry_position_phase_does_not_pull_toward_final_heading_too_early(monkeypatch):
    g,checker=free_world();g.time=1.;g.free_at[:]=1.;g.revision+=1
    goal=np.array([.6,1.,0.]);entry=goal.copy();entry[0]-=.4
    yaw=np.arctan2(entry[1],entry[0]);pose=np.array([0.,0.,yaw]);g.current_pose=pose.copy()
    p=Nav3DPolicy(g.config,'board');p.stage=2;p.grid,p.checker=g,checker
    p.target=SimpleNamespace(complete_anchor=True,fix=dict(time_s=1.,normal=np.array([-1.,0.])))
    monkeypatch.setattr(p.docking_candidates,'assess',lambda *a:(dict(status='pending_depth_evidence',goal_se2=goal.tolist()),goal.copy()))
    calls=[]
    def route(checker,start,target,**kwargs):
        calls.append(kwargs['require_yaw']);q=start.copy();q[:2]+=.09*np.array([np.cos(yaw),np.sin(yaw)])
        return dict(path=[start.tolist(),q.tolist()],commands=[[.12,0.]],complete=False,
            progress_m=.09,map_revision=g.revision,blocker=None,requires_goal_yaw=False)
    monkeypatch.setattr(p.body_planner,'route',route)
    command=p._travel(SimpleNamespace(time_s=1.),pose,True)
    assert calls==[False] and command[0]>0 and p._gate(pose,command)


def test_entry_heading_preparation_is_a_real_certified_prefix_not_a_zero_progress_route(monkeypatch):
    g,checker=free_world();g.time=1.;g.free_at[:]=1.;g.current_pose=np.zeros(3);g.revision+=1
    p=Nav3DPolicy(g.config,'board');p.stage=2;p.grid,p.checker=g,checker
    p.target=SimpleNamespace(complete_anchor=True,fix=dict(time_s=1.,normal=np.array([0.,-1.])))
    goal=np.array([0.,1.,np.pi/2])
    monkeypatch.setattr(p.docking_candidates,'assess',lambda *a:(dict(status='pending_depth_evidence',goal_se2=goal.tolist()),goal.copy()))
    monkeypatch.setattr(p,'_localization_view_model',lambda:None)
    monkeypatch.setattr(p.body_planner,'route',lambda *a,**k:(_ for _ in ()).throw(AssertionError('safe heading lost before position search')))
    command=p._travel(SimpleNamespace(time_s=1.),np.zeros(3),True)
    assert command[0]==0 and 0<command[1]<=.25 and p._gate(np.zeros(3),command)
    assert p.status=='nav3d_certified_entry_final_heading_prefix'


def test_entry_heading_prefix_cannot_authorize_unobserved_body_volume(monkeypatch):
    p=Nav3DPolicy(config(),'board');p.stage=2;p.grid.time=1.;p.grid.revision+=1
    p.target=SimpleNamespace(complete_anchor=True,fix=dict(time_s=1.,normal=np.array([0.,-1.])))
    goal=np.array([0.,1.,np.pi/2])
    monkeypatch.setattr(p.docking_candidates,'assess',lambda *a:(dict(status='pending_depth_evidence',goal_se2=goal.tolist()),goal.copy()))
    monkeypatch.setattr(p,'_localization_view_model',lambda:None)
    monkeypatch.setattr(p.body_planner,'route',lambda *a,**k:dict(path=[[0.,0.,0.]],commands=[],complete=False,
        progress_m=0.,map_revision=p.grid.revision,blocker=None,requires_goal_yaw=False))
    captured=[];monkeypatch.setattr(p,'_begin_observation',lambda *a,**k:captured.append(p.blocker) or np.zeros(2))
    before=p.grid.free_at.copy();command=p._travel(SimpleNamespace(time_s=1.),np.zeros(3),True)
    assert not command.any() and p.stage==2 and np.array_equal(before,p.grid.free_at)
    assert captured and captured[0]['missing_xyz_count']>0


def test_entry_heading_latches_across_measured_goal_jitter_without_free_space_writes():
    p=Nav3DPolicy(config(),'board');before=p.grid.free_at.copy();pose=np.array([.6,.03,.5])
    for goal in [np.array([1.,0.,0.]),np.array([1.03,.07,0.]),np.array([1.03,-.05,0.])]:
        selected,ready=p._target_approach_goal(pose,goal)
        assert not ready and p.approach_corridor_diagnostics['phase']=='heading'
        assert np.array_equal(selected[:2],pose[:2]) and selected[2]==goal[2]
        assert not p.approach_corridor_diagnostics['motion_authority']
    assert np.array_equal(before,p.grid.free_at)


def test_entry_heading_finishes_before_requesting_a_new_lateral_adjustment():
    p=Nav3DPolicy(config(),'board');pose=np.array([.6,.03,.5]);goal=np.array([1.,0.,0.])
    p._target_approach_goal(pose,goal)
    changed=np.array([1.03,-.05,0.]);p._target_approach_goal(pose,changed)
    pose[2]=0.;selected,ready=p._target_approach_goal(pose,changed)
    assert not ready and p.approach_corridor_diagnostics['phase']=='position'
    assert np.allclose(selected,[.63,-.05,0.])
    pose=np.array([.63,-.05,0.]);selected,ready=p._target_approach_goal(pose,changed)
    assert ready and np.array_equal(selected,changed)


def test_already_in_approach_line_does_not_chase_an_entry_point_behind_the_robot():
    p=Nav3DPolicy(config(),'board');pose=np.array([.72,.02,.5]);goal=np.array([1.,0.,0.])
    selected,ready=p._target_approach_goal(pose,goal)
    assert not ready and p.approach_corridor_diagnostics['phase']=='heading'
    assert np.array_equal(selected[:2],pose[:2])


def test_latched_entry_heading_uses_a_fresh_body_and_braking_certificate(monkeypatch):
    g,checker=free_world();g.time=1.;g.free_at[:]=1.;g.revision+=1
    pose=np.array([.6,.03,.3]);g.current_pose=pose.copy()
    p=Nav3DPolicy(g.config,'board');p.stage=2;p.grid,p.checker=g,checker
    p.target=SimpleNamespace(complete_anchor=True,fix=dict(time_s=1.,normal=np.array([-1.,0.])))
    goal=np.array([1.,0.,0.])
    monkeypatch.setattr(p.docking_candidates,'assess',lambda *a:(dict(status='pending_depth_evidence',goal_se2=goal.tolist()),goal.copy()))
    monkeypatch.setattr(p,'_localization_view_model',lambda:None)
    monkeypatch.setattr(p.body_planner,'route',lambda *a,**k:(_ for _ in ()).throw(AssertionError('alignment lost to another XY route')))
    command=p._travel(SimpleNamespace(time_s=1.),pose,True)
    assert command[0]==0 and -.25<=command[1]<0 and p._gate(pose,command)
    assert p.status=='nav3d_certified_entry_final_heading_prefix' and p.stage==2
    assert not p.action_audit['route_certified'] and not p.action_audit['planning_goal_route_certified']


def test_entry_position_latch_cannot_exceed_lateral_readiness(tmp_path):
    import json,pytest
    from pathlib import Path
    original=json.loads((Path(__file__).resolve().parents[1]/'config/femto_stage2_nav3d_v4.json').read_text())
    for value in [0.,.051]:
        invalid=deepcopy(original);invalid['target_approach_corridor']['entry_position_latch_m']=value
        path=tmp_path/'invalid_latch.json';path.write_text(json.dumps(invalid))
        with pytest.raises(ValueError,match='Entry position latch'):
            load_nav3d(path)


def test_adaptive_sparse_pixels_match_full_box_proof_with_invalid_depths():
    from femto_dev.stage2_evidence import SparseRectangleProofCache
    from femto_dev.three_stage import measured_box_proof
    c=config();rng=np.random.default_rng(20)
    points=rng.uniform([-.6,-.6,.26],[.6,.6,2.7],(700,3))
    cache=SparseRectangleProofCache(direct_limit=2048)
    for sequence in range(3):
        depth=np.full((512,512),2.5,np.float32)
        for value in [0.,np.nan,np.inf,-1.,c['camera']['depth_max_m']+1]:
            x,y=rng.integers(20,480,size=2);depth[y:y+8,x:x+8]=value
        depth.setflags(write=False)
        for xy,z in [(.0125,.025),(.05,.05)]:
            expected=measured_box_proof(points,np.eye(4),depth,c['camera'],c['mapping'],xy,z)
            actual=cache.proof(points,np.eye(4),depth,c['camera'],c['mapping'],xy,z,sequence)
            assert np.array_equal(expected,actual) and expected.any() and (~expected).any()
    assert cache.direct_misses>0


def test_sparse_pixel_cache_distinguishes_sources_and_bounds_its_storage():
    from femto_dev.stage2_evidence import SparseRectangleProofCache
    c=config();cache=SparseRectangleProofCache(direct_limit=2048,rectangle_limit=3)
    points=np.array([[0.,0.,1.],[-.2,0.,1.],[.2,0.,1.],[0.,.2,1.]])
    free=np.full((512,512),2.5,np.float32);blocked=np.zeros_like(free)
    free.setflags(write=False);blocked.setflags(write=False)
    for depth,expected in [(free,True),(blocked,False),(free,True)]:
        result=cache.proof(points,np.eye(4),depth,c['camera'],c['mapping'],.0125,.025,7)
        assert (result==expected).all() and len(cache.rectangles)<=3
    one=SparseRectangleProofCache(direct_limit=2048)
    for _ in range(2):
        assert one.proof(points,np.eye(4),free,c['camera'],c['mapping'],.0125,.025,7).all()
    assert one.direct_hits>=len(points)


def test_sparse_pixel_queries_do_not_cache_writable_depth_inputs():
    from femto_dev.stage2_evidence import SparseRectangleProofCache
    c=config();cache=SparseRectangleProofCache(direct_limit=2048)
    depth=np.full((512,512),2.5,np.float32);points=np.array([[0.,0.,1.]])
    assert cache.proof(points,np.eye(4),depth,c['camera'],c['mapping'],.0125,.025,1).all()
    depth[:]=0.
    assert not cache.proof(points,np.eye(4),depth,c['camera'],c['mapping'],.0125,.025,1).any()
    assert not cache.rectangles


def test_sparse_pixel_queries_preserve_float32_rounding_at_strict_proof_boundary():
    from femto_dev.stage2_evidence import SparseRectangleProofCache
    from femto_dev.three_stage import measured_box_proof
    c=config();depth=np.full((512,512),2.00000003,np.float64);depth.setflags(write=False)
    error=c['mapping']['depth_error_constant_m']+c['mapping']['depth_error_quadratic_m']*4.
    boundary=2.-error-.0125
    points=np.array([[0.,0.,boundary+offset] for offset in [-1e-8,-1e-11,0.,1e-11,1e-8]])
    expected=measured_box_proof(points,np.eye(4),depth,c['camera'],c['mapping'],.0125,.025)
    actual=SparseRectangleProofCache(direct_limit=2048).proof(points,np.eye(4),depth,c['camera'],c['mapping'],.0125,.025,1)
    assert np.array_equal(actual,expected) and expected.any() and (~expected).any()


def test_lattice_soft_budget_stops_search_but_preserves_its_certified_prefix(monkeypatch):
    import femto_dev.stage2_lattice as lattice
    grid,checker=free_world();grid.config['development']['stage2_navigation']['search']['soft_wall_budget_s']=1.
    clock=iter([0.,2.,2.]);monkeypatch.setattr(lattice,'time',SimpleNamespace(monotonic=lambda:next(clock)))
    route=BodyLatticePlanner(grid.config).route(checker,np.zeros(3),np.array([.9,0.,0.]))
    assert route['expansions']==1 and not route['complete'] and route['progress_m']>0
    assert route['elapsed_wall_s']==2. and route['commands']
    assert checker.motion(np.zeros(3),route['commands'][0],route['primitive_s'])


def test_selected_default_pending_goal_uses_the_normal_observation_standoff(monkeypatch):
    g,checker=free_world(entry=False);g.time=1.;g.free_at[:]=1.;g.revision+=1;g.current_pose=np.zeros(3)
    p=Nav3DPolicy(g.config,'board');p.stage=2;p.grid,p.checker=g,checker
    assert not p.settings['target_approach_corridor']['enabled']
    assert not p.settings['approach_pending_endpoint_with_certified_prefix']
    goal=np.array([1.,0.,0.]);p.target=SimpleNamespace(complete_anchor=True,fix=dict(time_s=1.,normal=np.array([-1.,0.])))
    monkeypatch.setattr(p.docking_candidates,'assess',lambda *a:(dict(status='pending_depth_evidence',goal_se2=goal.tolist()),goal.copy()))
    selected=[]
    def route(checker,start,target,**kwargs):
        selected.append((target.copy(),kwargs['require_yaw']))
        return dict(path=[start.tolist(),[.09,0.,0.]],commands=[[.12,0.]],complete=False,
                    progress_m=.09,map_revision=g.revision,blocker=None,requires_goal_yaw=True)
    monkeypatch.setattr(p.body_planner,'route',route)
    command=p._travel(SimpleNamespace(time_s=1.),np.zeros(3),True)
    assert selected and np.allclose(selected[0][0],[.52,0.,0.]) and selected[0][1]
    assert command[0]>0 and p._gate(np.zeros(3),command) and p.stage==2
    assert p.action_audit['planning_goal_role']=='target_observation_approach' and not p.action_audit['route_certified']
    assert p.approach_corridor_diagnostics is None


def test_selected_default_handover_still_requires_a_complete_body_connector(monkeypatch):
    g,checker=free_world(entry=False);g.time=1.;g.free_at[:]=1.;g.revision+=1
    pose=np.array([.8,0.,0.]);g.current_pose=pose.copy()
    p=Nav3DPolicy(g.config,'board');p.stage=2;p.grid,p.checker=g,checker;p.close['approach_handover_m']=.25
    goal=np.array([1.,0.,0.]);p.target=SimpleNamespace(complete_anchor=True,fix=dict(time_s=1.,normal=np.array([-1.,0.])))
    monkeypatch.setattr(p.docking_candidates,'assess',lambda *a:(dict(status='certified_endpoint',goal_se2=goal.tolist()),goal.copy()))
    actual=p.body_planner.route
    monkeypatch.setattr(p.body_planner,'route',lambda *a,**k:dict(path=[pose.tolist()],commands=[],complete=False,
        progress_m=0.,map_revision=g.revision,blocker=None,requires_goal_yaw=True))
    monkeypatch.setattr(p,'_begin_observation',lambda *a,**k:np.zeros(2))
    p._travel(SimpleNamespace(time_s=1.),pose,True)
    assert p.stage==2
    monkeypatch.setattr(p.body_planner,'route',actual)
    p._travel(SimpleNamespace(time_s=1.1),pose,True)
    assert p.stage==3 and p.status=='nav3d_certified_alignment_handover'
    assert p.route['complete'] and p.action_audit['route_certified']
    assert np.allclose(p.action_audit['planning_goal_se2'],goal)
