import numpy as np
from types import SimpleNamespace
from rgbnav.stage3_attitude import AttitudeStage3Navigator
from test_current_edge_parking import fixture


def test_attitude_initialization_preserves_original_reserved_position(monkeypatch):
    config,grid,nav,pose,obj,front=fixture()
    nav.__class__=AttitudeStage3Navigator
    nav._pose=np.array([.45,0.,.16]);nav._grid=grid
    nav.practical_goal=np.array([.5,.015,0.]);nav.docking_standoff=.5
    nav.install_stage3('servo');nav.practical_phase='align'
    nav.parking_geometry=lambda target,t:front
    # Stop after initialization, before original visual arrival bookkeeping.
    monkeypatch.setattr('rgbnav.stage3_attitude.Stage3Navigator.finish_practical',lambda self,target,t:None)
    goal=nav.practical_goal.copy()
    nav.finish_practical(obj,0.)
    assert np.array_equal(nav.practical_goal,goal)
    assert nav.stage3_reference['attitude_only']
    assert nav.stage3_tracker is not False
    assert all(stage.kind=='turn' and not stage.controls[:,0].any() for stage in nav.stage3_tracker.stages)
