"""Background detections stay causal and survive map growth without misprojection."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from rgbnav.contracts import load_config,Observation
from rgbnav.curvature_map import CurvatureMap
from rgbnav.background_perception import BackgroundPerception


class Models:
    def detect(self,rgb,category):return [{"test":"detection"}]
    def score(self,rgb,category):return np.array([.2,.4,.6])


class Target:
    def __init__(self):self.received=[]
    def update(self,detections,geometry,stamp):self.received.append((geometry,stamp))


def setup():
    config=load_config(Path(__file__).parents[1]/"config/method.json")
    grid=CurvatureMap(config);target=Target();models=Models()
    return grid,target,BackgroundPerception(models,models)


def test_background_result_uses_capture_geometry_and_timestamp():
    grid,target,worker=setup();geometry=SimpleNamespace(marker="captured_pose")
    try:
        assert worker.submit(Observation(np.zeros((480,640,3),np.uint8),1.),geometry,"sink",grid,detect=True,semantic=False)
        worker.future.result()
        info=worker.consume(target,grid,1.2,.7)
        assert target.received==[(geometry,1.)] and info["age_s"]==1.2-1.
    finally:worker.reset();worker.executor.shutdown()


def test_stale_background_results_do_not_update_target():
    grid,target,worker=setup()
    try:
        worker.submit(Observation(np.zeros((480,640,3),np.uint8),1.),None,"sink",grid,detect=True,semantic=False)
        worker.future.result();info=worker.consume(target,grid,2.,.7)
        assert info["dropped_stale_result"] and not target.received
    finally:worker.reset();worker.executor.shutdown()


def test_semantics_keeps_source_world_location_after_map_growth():
    grid,target,worker=setup();world=np.array([[1.,.5]])
    grid._semantic_samples=(grid.cells(world),np.array([.5]),np.array([1.]))
    try:
        worker.submit(Observation(np.zeros((480,640,3),np.uint8),1.),None,"sink",grid,detect=False,semantic=True)
        worker.future.result();grid.ensure(np.array([[-15.,-8.]]))
        original=grid._semantic_samples;worker.consume(target,grid,1.1,.7)
        assert np.isclose(grid.semantic_values()[tuple(grid.cells(world)[0])],.4)
        assert grid._semantic_samples is original
    finally:worker.reset();worker.executor.shutdown()


def test_reset_discards_previous_episode_job():
    grid,target,worker=setup()
    try:
        worker.submit(Observation(np.zeros((480,640,3),np.uint8),1.),None,"sink",grid,detect=True,semantic=False)
        worker.reset()
        assert worker.consume(target,grid,1.2,.7) is None and not target.received
    finally:worker.executor.shutdown()
