"""Regression for real moving metric detections never receiving a stopped pair."""
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.synchronous_execution import REMOVED_MODULES
from rgbd_v4.basin_acquisition_policy import BasinAcquisitionPolicy
from rgbd_v4.policy import TargetCenteredPolicy


@pytest.fixture
def policy(monkeypatch):
    for name in REMOVED_MODULES:monkeypatch.delitem(sys.modules,name,raising=False)
    import rgbd_v4.basin_acquisition_policy as module
    cfg=load_nav3d(Path(module.__file__).parents[1]/'config/femto_depth_v4_target_centered_v30.json')
    p=BasinAcquisitionPolicy(cfg,'sink')
    yield p
    p.shutdown()


def setup(p,monkeypatch,valid=True,complete=True,age=.1,fix=None):
    p.stage=2;p.phase='transit';p.transfer_required=False
    p.travel_history=SimpleNamespace(record=lambda *a:None)
    p._refresh_circle=lambda:SimpleNamespace(clear=lambda *a:True)
    p._target_available=lambda *a:False
    p.target=SimpleNamespace(fix=fix,p=dict(local_source_age_s=1.),
        live=lambda *a:dict(valid=valid,current_complete=complete,source_age_s=age))
    p.transit_path=np.array([[0.,0.],[.6,0.]])
    p.transit_role='bearing_observation';p.route_tracking=object()
    monkeypatch.setattr(TargetCenteredPolicy,'_travel',lambda *a:np.array([.12,0.]))


def test_moving_metric_detection_stops_and_discards_old_exploration_route(policy,monkeypatch):
    setup(policy,monkeypatch)
    command=policy._travel(SimpleNamespace(time_s=37.1,sequence=371),np.zeros(3),False)
    assert not command.any()
    assert policy.status=='v30_stop_for_first_metric_basin_pair'
    assert policy.transit_path is None and policy.route_tracking is None
    assert policy.target.fix is None and policy.transfer_state=='locate'
    assert policy.transit_brake_pending


def test_stopped_metric_view_keeps_waiting_instead_of_one_frame_restart(policy,monkeypatch):
    setup(policy,monkeypatch)
    for seq in range(371,377):
        command=policy._travel(SimpleNamespace(time_s=seq/10,sequence=seq),np.zeros(3),True)
        assert not command.any() and policy.target.fix is None


@pytest.mark.parametrize('evidence',[
    dict(valid=False),dict(complete=False),dict(age=1.1),dict(fix={'sequence':375})
])
def test_unusable_or_already_committed_measurement_does_not_repeat_first_acquisition(policy,monkeypatch,evidence):
    setup(policy,monkeypatch,**evidence)
    command=policy._travel(SimpleNamespace(time_s=37.1,sequence=371),np.zeros(3),True)
    assert command[0]==.12
