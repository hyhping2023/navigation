"""A one-frame target glimpse must not fall between periodic SAM captures."""
from pathlib import Path
import threading

import numpy as np

from rgbnav.continuous_policy import ContinuousPolicy
from rgbnav.contracts import load_config
from rgbnav.geometry import create_geometry
from rgbnav.lidar_contracts import LidarObservation
from rgbnav.perception_schedule import detection_due
from test_laser_only_pipeline import cloud


def config():return load_config(Path(__file__).parents[1]/'config/method_r16_final.json')


def test_angular_cadence_captures_a_glimpse_between_old_periodic_queries():
    def capture(settings):
        last=-1e6;last_yaw=None;captured=[]
        for frame in range(11):
            t=frame*.1;yaw=frame*.07
            if detection_due(settings,t,last,yaw,last_yaw):
                captured.append(frame);last=t;last_yaw=yaw
        return captured
    assert 4 not in capture(dict(period_s=.5))
    assert 4 in capture(config()['perception'])


def test_yaw_wrap_noise_and_minimum_period_do_not_create_unbounded_queries():
    s=config()['perception']
    assert not detection_due(s,.1,0.,-np.pi+.01,np.pi-.01)
    assert not detection_due(s,.05,0.,.3,0.)
    assert not detection_due(s,.4,0.,.01,0.)
    assert detection_due(s,.5,0.,0.,0.)


class Models:
    def __init__(self):self.captured=[]
    def detect(self,rgb,category):self.captured.append(int(rgb[0,0,0]));return []
    def score(self,rgb,category):return np.array([.1,.1,.1])


def observation(frame):
    t=frame*.1;rgb=np.zeros((480,640,3),np.uint8);rgb[0,0,0]=frame
    return LidarObservation(rgb,t,lidar_points=cloud((0.,0.,frame*.07)),lidar_time_s=t)


def test_public_policy_captures_search_frames_asynchronously_before_confirmation():
    c=config();models=Models();policy=ContinuousPolicy(c,create_geometry(c,'cpu'),models,models)
    try:
        policy.reset('toaster')
        for frame in range(5):
            result=policy.step(observation(frame))
            assert result['perception_capture_mode']=='background'
            assert not result['target_state']['confirmed']
            policy.background.future.result(timeout=2.)
        assert models.captured==[0,1,2,3,4]
    finally:policy.background.reset();policy.background.executor.shutdown()


def test_busy_detector_keeps_one_job_and_next_capture_is_fresh():
    c=config();started=threading.Event();release=threading.Event()
    class Blocking(Models):
        def detect(self,rgb,category):
            self.captured.append(int(rgb[0,0,0]));started.set()
            assert release.wait(timeout=5.)
            return []
    models=Blocking();policy=ContinuousPolicy(c,create_geometry(c,'cpu'),models,models)
    try:
        policy.reset('toaster');policy.step(observation(0));assert started.wait(timeout=2.)
        first=policy.background.future;policy.step(observation(1))
        assert policy.background.future is first and policy.last_perception==0.
        release.set();first.result(timeout=2.)
        policy.step(observation(2));policy.background.future.result(timeout=2.)
        assert models.captured==[0,2]
    finally:release.set();policy.background.reset();policy.background.executor.shutdown()
