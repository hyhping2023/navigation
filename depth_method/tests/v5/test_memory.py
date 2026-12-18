"""Run with the navigation virtualenv; these tests use deterministic geometry and IPC fixtures."""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, main
import json
import math
import sys
import tempfile

import numpy as np

DEPTH = Path(__file__).resolve().parents[2]
PARENT = DEPTH / 'releases/rgbd-v4final/source/depth_method'
sys.path[:0] = [str(PARENT), str(PARENT.parent / "our_method"), str(DEPTH)]
from femto_dev.navigation import NativeFrame
from rgbd_v2.semantic_async import SemanticSource
from rgbd_v5.memory import ObjectMemory, Sighting
from rgbd_v5.policy import MemoryNavigationPolicy, SurveyFrame, SurveyWorker
from rgbd_v5.transport import FileSemanticDetector


class Slam:
    correction_revision = 0
    stationary_rotation = False

    def __init__(self):
        self.offset = np.zeros(3)

    def source_pose(self, anchor, pose):
        return np.array(pose) + self.offset


def frame(seq=7, stamp=2.):
    return NativeFrame(np.zeros((10, 10, 3), np.uint8), np.ones((10, 10), np.float32),
                       stamp, stamp, stamp, seq)


class Tests(TestCase):
    def setUp(self):
        from femto_dev.stage2_nav3d import load_nav3d
        self.config = load_nav3d(PARENT / 'config/femto_depth_v4_target_centered_v38.json')
        self.memory = ObjectMemory(self.config)
        self.slam = Slam()

    def sight(self, label, sequence, x, view=(0., 0., 0.), bearing=0.):
        return Sighting(label, 0, np.array(view), sequence, float(sequence), bearing,
                        None if x is None else np.array([x, 0., .6]), .9)

    def test_instances_and_graph_correction(self):
        self.memory.merge(self.sight('board', 1, 1.), self.slam, set())
        used = set()
        self.memory.merge(self.sight('board', 3, 1.1), self.slam, used)
        self.memory.merge(self.sight('board', 3, 1.2), self.slam, used)
        self.assertEqual([s.observations for s in self.memory.entries], [2, 1])
        self.slam.offset = np.array([2., 3., math.pi/2])
        rows = self.memory.snapshot(self.slam)
        np.testing.assert_allclose(rows[0]['view_xy'], [2., 3.])
        np.testing.assert_allclose(rows[0]['center_xy'], [2., 4.1])
        self.assertAlmostEqual(rows[0]['bearing_rad'], math.pi/2)

    def test_no_depth_retains_only_view_and_bearing(self):
        adapter = SimpleNamespace(kr=np.eye(3), rgb_from_depth=np.eye(4),
            project=lambda f: (None, np.empty((0,3)), None, None, None, np.empty((0,2)), np.zeros(0,bool)))
        source = SemanticSource(frame(), 0, (1., 2., 0.), 'board', 'first')
        item = dict(label='fridge', mask=np.ones((10,10),bool), score=.9)
        self.memory.observe(source, [item], adapter, self.slam, survey=True)
        self.memory.observe(source, [item], adapter, self.slam, survey=True)
        self.assertEqual(self.memory.surveys, 1)
        row, = self.memory.snapshot(self.slam)
        self.assertIsNone(row['center_xy'])
        self.assertTrue(math.isfinite(row['bearing_rad']))
        self.assertEqual(row['view_xy'], [1., 2.])

    def test_capture_time_schedule(self):
        submitted = []
        inner = SimpleNamespace(submit=lambda source: submitted.append(source) is None)
        policy = SimpleNamespace(stage=2)
        worker = SurveyWorker(inner, policy)
        for i in range(10):
            if i == 7:
                policy.stage = 3
            f = frame(i, .5*i)
            worker.submit(SemanticSource(f, 0, (0.,0.,0.), 'sink', 'next'))
        self.assertEqual([s.frame.sequence for s in submitted if isinstance(s.frame,SurveyFrame)], [0,6])
        self.assertEqual(len(submitted), 10)

    def test_survey_transport_preserves_primary_detection(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            detector = FileSemanticDetector(path)
            f = SurveyFrame(**vars(frame()))
            shape = (0, *f.rgb.shape[:2])
            np.savez_compressed(path/'000007.response.npz', masks=np.zeros(shape,bool), scores=[],
                surface_masks=np.zeros(shape,bool),surface_scores=[],survey_performed=True,
                survey_masks=np.ones((1,10,10),bool), survey_labels=['sink'], survey_scores=[.9])
            primary = detector.detect(f, 'board')
            self.assertEqual(len(primary), 0)
            self.assertEqual(primary.inventory[0]['label'], 'sink')
            request = json.loads((path/'000007.request.json').read_text())
            self.assertTrue(request['survey'])
            self.assertEqual(request['category'], 'board')

    def routes(self, **kwargs):
        base=SimpleNamespace(blocked=np.zeros((3,3),bool),cell=lambda point:np.floor(point[:2]))
        return SimpleNamespace(base=base, **kwargs)

    def policy_at_remembered_position(self):
        # Only map planning and physical motion certification are supplied as fixtures.
        p = object.__new__(MemoryNavigationPolicy)
        p.odometry=self.slam
        p.target=SimpleNamespace(fix=None)
        p.transfer_source=None
        p.leg=2
        p.recall=None
        p.tried=set()
        p.no_route={}
        p.grid=SimpleNamespace(semantic_memory=self.memory)
        p.recall_events=[]
        p.prior_sights=[(0,self.sight('board',22,1.2))]
        p.op=dict(transfer_observation_radius_m=1.5,target_endpoint_tolerance_m=.015,
                  staging_yaw_rad=.07,staging_observe_s=3.)
        p.v4=dict(center_angular_speed_rad_s=.2)
        p.current_applied=np.zeros(2)
        p._planning_circle=lambda: self.routes(clear=lambda point:True)
        p._refresh_circle=p._planning_circle
        p._waiting_for_pivot_reference=lambda command:False
        p._gate=lambda pose,cmd:True
        return p

    def test_recall_faces_live_camera_then_releases_on_miss(self):
        p=self.policy_at_remembered_position()
        pose=np.array([0.,0.,math.pi/2])
        cmd=p._transfer_travel(frame(),pose,True)
        self.assertLess(cmd[1],0.)
        self.assertEqual(cmd[0],0.)
        self.assertIsNone(p.target.fix)
        pose[2]=0.
        p._transfer_travel(frame(8,3.),pose,True)
        self.assertEqual(p.status,'v5_wait_for_current_sam')
        p._transfer_travel(frame(9,6.),pose,True)
        self.assertIsNone(p.recall)
        self.assertEqual(p.recall_events[-1]['event'],'memory_view_unconfirmed')

    def test_unreachable_view_never_dispatches_a_route(self):
        p=self.policy_at_remembered_position()
        p._planning_circle=lambda:self.routes(clear=lambda point:False)
        self.assertFalse(p._choose_recall(frame(),np.zeros(3)))
        self.assertIsNone(p.recall)
        self.assertIsNone(p.target.fix)

    def test_current_sam_fix_releases_memory_and_returns_to_v4(self):
        from unittest.mock import patch
        from rgbd_v4.navigation_core import NavigationPolicy
        p=self.policy_at_remembered_position()
        p._transfer_travel(frame(),np.zeros(3),True)
        p.target.fix={'sequence':15}
        expected=np.array([.04,0.])
        with patch.object(NavigationPolicy,'_transfer_travel',return_value=expected) as parent:
            np.testing.assert_equal(p._transfer_travel(frame(16,4.),np.zeros(3),True),expected)
            parent.assert_called_once()
        self.assertIsNone(p.recall)
        self.assertEqual(p.recall_events[-1]['event'],'current_target_acquired')

    def test_motion_rejection_falls_back_without_establishing_a_target(self):
        p=self.policy_at_remembered_position()
        p._gate=lambda pose, command:False
        cmd=p._transfer_travel(frame(),np.array([0.,0.,math.pi/2]),True)
        np.testing.assert_equal(cmd,[0.,0.])
        self.assertIsNone(p.recall)
        self.assertIsNone(p.target.fix)
        self.assertEqual(p.recall_events[-1]['event'],'memory_turn_blocked')

    def test_route_endpoint_uses_the_observed_side(self):
        p=self.policy_at_remembered_position()
        routes=self.routes(clear=lambda point:True,
            plan=lambda start,end:np.array([start[:2],end]))
        p._planning_circle=lambda:routes
        self.assertTrue(p._choose_recall(frame(42,7.),np.array([3.5,0.,math.pi])))
        # The object is at x=1.2. Its original observation was on the negative-x side.
        np.testing.assert_allclose(p.transit_path[-1],[0.,0.])
        self.assertEqual(p.recall_events[-1]['source_sequence'],22)
        self.assertIsNone(p.target.fix)

    def test_cross_goal_survey_keeps_original_capture(self):
        source=SemanticSource(frame(8,1.),0,(1.,2.,.5),'board','old')
        items=SimpleNamespace(inventory=[dict(label='fridge')])
        result=dict(source=source,detections=items)
        inner=SimpleNamespace(poll=lambda:[result])
        observations=[]
        memory=SimpleNamespace(observe=lambda *args,**kwargs:observations.append((args,kwargs)))
        policy=SimpleNamespace(stage=2,category='sink',grid=SimpleNamespace(time=2.,semantic_memory=memory),
                               adapter=object(),odometry=self.slam)
        worker=SurveyWorker(inner,policy)
        self.assertEqual(worker.poll(),[result])
        self.assertIs(observations[0][0][0],source)
        policy.grid.time=.9
        worker.poll()
        self.assertEqual(len(observations),1)

    def test_opposite_out_of_range_bearings_are_distinct(self):
        self.memory.merge(self.sight('sink',1,None,bearing=0.),self.slam,set())
        self.memory.merge(self.sight('sink',2,None,bearing=math.pi),self.slam,set())
        self.assertEqual(len(self.memory.entries),2)

    def test_nearby_oblique_pose_still_returns_to_original_view(self):
        p=self.policy_at_remembered_position()
        p._planning_circle=lambda:self.routes(clear=lambda point:True,
            plan=lambda start,end:np.array([start[:2],end]))
        pose=np.array([1.,-.8,0.])
        p._choose_recall(frame(23,3.),pose)
        np.testing.assert_equal(p.transit_path[-1],[0.,0.])
        p.target.fix={'sequence':24}
        p.transit_path=None  # A map invalidation removed the committed route.
        np.testing.assert_equal(p._transfer_travel(frame(25,4.),pose,True),[0.,0.])
        self.assertIsNone(p.recall)
        self.assertEqual(p.recall_events[-1]['event'],'memory_route_invalidated')

    def test_temporarily_blocked_view_reopens_after_map_update(self):
        p=self.policy_at_remembered_position()
        calls=[]
        routes=self.routes()
        def clear(point):
            calls.append(point)
            return routes.base.blocked[0,0] == 0
        routes.clear=clear
        routes.base.blocked[0,0]=True
        p._planning_circle=lambda:routes
        self.assertFalse(p._choose_recall(frame(),np.zeros(3)))
        count=len(calls)
        self.assertFalse(p._choose_recall(frame(),np.zeros(3)))
        self.assertEqual(len(calls),count)
        routes.base.blocked[0,0]=False
        self.assertTrue(p._choose_recall(frame(),np.zeros(3)))

    def test_arrival_side_survives_later_survey_and_guides_live_target(self):
        p=self.policy_at_remembered_position()
        entry=dict(anchor=0,pose=[0.,0.,0.],sequence=22)
        parked=dict(anchor=0,pose=[.5,0.,0.],sequence=30)
        self.memory.remember_arrival(self.sight('board',22,1.2),self.slam,entry,parked)
        self.memory.merge(self.sight('board',55,-1.1,view=(2.4,0.,0.)),self.slam,set())
        row,=self.memory.snapshot(self.slam)
        self.assertEqual(row['sequence'],55)
        self.assertEqual(row['service_view']['sequence'],30)
        np.testing.assert_equal(row['service_view']['parked'],parked['pose'])
        p.prior_sights=list(enumerate(self.memory.entries))
        p.target.fix={'sequence':60}
        p._transfer_travel(frame(60,6.),np.zeros(3),False)
        self.assertTrue(p.recall_events[0]['from_service'])
        self.assertEqual(p.recall_events[0]['viewpoint'],entry['pose'][:2])
        self.slam.offset[:]=[2.,1.,.1]
        np.testing.assert_allclose(self.memory.service_view(0,self.slam)['parked'],[2.5,1.,.1])

    def test_reoccupied_entry_resumes_orientation_only_after_same_instance_confirmation(self):
        from unittest.mock import patch
        p = MemoryNavigationPolicy(self.config, 'board')
        p.recalled_instance = 0
        entry = dict(anchor=0, pose=[0., 0., 0.], sequence=30)
        self.memory.remember_arrival(self.sight('board', 22, 1.2), self.slam, entry, entry)
        p.odometry = self.slam
        p.grid.semantic_memory = self.memory
        p.target.fix = dict(time_s=3., sequence=31)
        p.target.latest_center = lambda: np.array([1.2, 0., .6])
        p.transfer_required = True
        with patch('rgbd_v4.navigation_core.NavigationPolicy._front_update_transfer_observation'):
            p._front_update_transfer_observation(frame(32, 3.2), np.zeros(3), True)
            self.assertIsNone(p.staging_orientation)
            p.transfer_required = False
            p._front_update_transfer_observation(frame(32, 3.2), np.ones(3), True)
            self.assertIsNone(p.staging_orientation)
            p._front_update_transfer_observation(frame(32, 3.2), np.zeros(3), False)
            self.assertIsNone(p.staging_orientation)
            p.target.latest_center = lambda: np.array([2.1, 0., .6])
            p._front_update_transfer_observation(frame(32, 3.2), np.zeros(3), True)
            self.assertIsNone(p.staging_orientation)
            p.target.latest_center = lambda: np.array([1.2, 0., .6])
            p._front_update_transfer_observation(frame(32, 3.2), np.zeros(3), True)
            self.assertEqual(p.staging_orientation['started_s'], 3.2)
            self.assertEqual(p.transfer_events[-1]['event'], 'remembered_entry_reoccupied')
            self.assertFalse(p.terminal)

    def test_basin_stop_profile_is_local_to_goal(self):
        p=MemoryNavigationPolicy(self.config,'board')
        original=self.config['development']['stage2_navigation']['v4']
        p.reset_goal_observation('sink')
        self.assertAlmostEqual(p.v4['desired_gap_m']+p.v4['endpoint_target_tolerance_m'],.24)
        self.assertAlmostEqual(original['endpoint_target_tolerance_m'],.025)
        p.reset_goal_observation('fridge')
        self.assertIs(p.v4,original)

    def test_basin_at_23cm_needs_two_current_stopped_sources(self):
        from unittest.mock import patch
        p=MemoryNavigationPolicy(self.config,'sink')
        p.phase='entry'
        p.stage=3
        p.current_applied=np.zeros(2)
        p._gate=lambda pose,command: True
        gap=dict(valid=True,associated_with_target=True,front_gap_m=.23)
        live=dict(valid=True,horizontal_complete=True,source_age_s=.2,identity_age_s=0.,
                  center_error=0.,identity_source_sequence=10,source_sequence=10,source_time_s=1.)
        p.target.live_with_depth=lambda f,pose:live.copy()
        with patch('rgbd_v4.approach.measured_gap',return_value=gap):
            p._align(frame(10,1.),np.zeros(3),False)
            self.assertFalse(p.terminal)
            p._align(frame(11,1.1),np.zeros(3),True)
            p._align(frame(16,1.6),np.zeros(3),True)
            self.assertFalse(p.terminal)
            live.update(valid=False,identity_age_s=1.5)
            p._align(frame(17,1.7),np.zeros(3),True)
            self.assertEqual(p.status,'v37_wait_current_basin_identity_and_depth')
            live.update(valid=True,identity_age_s=0.,identity_source_sequence=18)
            p._align(frame(18,1.8),np.zeros(3),True)
            self.assertFalse(p.terminal)
            live.update(identity_source_sequence=23)
            p._align(frame(23,2.3),np.zeros(3),True)
            self.assertEqual(p.status,'arrived_rgbd_confirmed')


if __name__ == '__main__':
    main()
