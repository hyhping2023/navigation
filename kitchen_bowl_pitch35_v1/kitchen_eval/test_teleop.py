import json
import unittest
from pathlib import Path
from .teleop import KeyboardController
from .suite_episode import validate_action


class KeyboardTests(unittest.TestCase):
    def setUp(self):
        folder = Path(__file__).resolve().parents[1]
        home = json.loads((folder / 'robot/home.json').read_text())
        names = list(home) + [f'xarm_{side}_finger_joint{i}' for side in ('left','right') for i in (1,2)]
        self.obs = dict(joint_names=names, joints=list(home.values())+[.04]*4,
                        joint_limits=[[-3.14,3.14]]*14+[[0,.044]]*4, dt=.2)
        self.control = KeyboardController()

    def test_stop_opposite_keys_and_velocity_limit(self):
        c = self.control
        self.assertEqual(c.action(self.obs, {'KeyW','KeyS'})['base_velocity'], [0,0,0])
        a = c.action(self.obs, {'KeyW','KeyA'})
        self.assertLessEqual(sum(x*x for x in a['base_velocity'][:2])**.5, .08)
        self.assertEqual(c.action(self.obs, set())['base_velocity'], [0,0,0])
        validate_action(a, self.obs['joints'], self.obs['joint_limits'])

    def test_grip_stays_closed_after_release_and_other_arm_switch(self):
        c = self.control
        a = c.action(self.obs, {'KeyC'}, side='left')
        self.assertLess(a['joints'][-4], .04)
        self.assertEqual(a['joints'][-4], a['joints'][-3])
        b = c.action(self.obs, set(), side='right')
        self.assertEqual(b['joints'][-4:], a['joints'][-4:])
        self.assertEqual(b['joints'][:14], a['joints'][:14])

    def test_joint_jog_changes_only_selected_joint_and_obeys_limit(self):
        a = self.control.action(self.obs, {'Equal'}, mode='joint', joint=2)
        differences = [i for i,(x,y) in enumerate(zip(a['joints'],self.obs['joints'])) if x!=y]
        self.assertEqual(differences, [2])
        validate_action(a, self.obs['joints'], self.obs['joint_limits'])

    def test_cartesian_move_is_finite_and_selected_arm_only(self):
        a = self.control.action(self.obs, {'ArrowUp'})
        self.assertEqual(a['joints'][1:14:2],self.obs['joints'][1:14:2])
        self.assertLessEqual(max(abs(x-y) for x,y in zip(a['joints'],self.obs['joints'])),.061)
        validate_action(a,self.obs['joints'],self.obs['joint_limits'])


class SessionTests(unittest.TestCase):
    def test_pause_heartbeat_loss_and_finish_preserve_episode(self):
        import tempfile
        import threading
        import time
        from .teleop import Session
        with tempfile.TemporaryDirectory() as td:
            s=Session(Path(td)); o=dict(joints=[0.],step=0)
            result=[]
            t=threading.Thread(target=lambda:result.append(s.act(o)))
            t.start(); time.sleep(.08)
            self.assertEqual(result,[])
            s.input(dict(finish=True))
            t.join(1)
            self.assertTrue(result[0]['done'])
            self.assertEqual(result[0]['base_velocity'],[0,0,0])
            s.finished=False;s.running=True;s.keys={'KeyW'};s.last_input=0
            t=threading.Thread(target=lambda:result.append(s.act(o)))
            t.start();time.sleep(.08)
            self.assertFalse(s.running)
            self.assertFalse(s.keys)
            s.input(dict(finish=True));t.join(1)

    def test_http_routes_reject_cross_origin_and_allow_review_files_only(self):
        import tempfile
        import threading
        from urllib.request import urlopen, Request
        from urllib.error import HTTPError
        from .teleop import Session,make_server
        with tempfile.TemporaryDirectory() as td:
            s=Session(Path(td));server=make_server(s,0)
            t=threading.Thread(target=server.serve_forever);t.start()
            try:
                root=f'http://127.0.0.1:{server.server_port}'
                self.assertIn('厨房键盘示教',urlopen(root).read().decode())
                self.assertIn('immersive-vr',urlopen(root+'/pico').read().decode())
                with self.assertRaises(HTTPError) as error:
                    urlopen(Request(root+'/input',data=b'{}',headers={'Origin':'http://wrong.test'}))
                self.assertEqual(error.exception.code,403)
                with self.assertRaises(HTTPError):urlopen(root+'/files/../../robot/home.json')
                self.assertFalse(json.load(urlopen(root+'/state'))['active'])
            finally:
                server.shutdown();t.join();server.server_close()

    def test_launcher_keeps_output_empty_for_existing_benchmark(self):
        import tempfile
        from unittest.mock import patch,Mock
        from .teleop import Session
        with tempfile.TemporaryDirectory() as td:
            s=Session(Path(td));s.port=8767
            with patch('subprocess.Popen',return_value=Mock()) as launch:
                s.start('B1')
                self.assertFalse(s.out.exists())
                self.assertTrue(Path(s.log.name).exists())
                self.assertIn('--endpoint',launch.call_args.args[0])
            s.log.close()
