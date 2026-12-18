import copy,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.synchronous_execution import REMOVED_MODULES
from rgbd_v4.basin_arrival import basin_arrival,BasinConfirmation
from rgbd_v4.basin_arrival_policy import BasinArrivalPolicy
from rgbd_v4.approach import Confirmation
from test_v4_basin_observation import setup_align


@pytest.fixture
def config(monkeypatch):
    for name in REMOVED_MODULES:monkeypatch.delitem(sys.modules,name,raising=False)
    import rgbd_v4.basin_arrival_policy as module
    return load_nav3d(Path(module.__file__).parents[1]/'config/femto_depth_v4_target_centered_v32.json')


def evidence():
    return (dict(valid=True,horizontal_complete=True,current_complete=False,
        source_age_s=8.,source_time_s=80.5,source_sequence=805,
        identity_age_s=.2,identity_source_sequence=885,center_error=.01),
        dict(valid=True,associated_with_target=True,front_gap_m=.217))


def assess(c,live,gap):
    nav=c['development']['stage2_navigation']
    return basin_arrival(live,gap,nav['v4'],nav['operable']['local_entry_reference_max_s'])


def test_fresh_partial_identity_can_confirm_original_complete_reference(config):
    live,gap=evidence();before=copy.deepcopy(live)
    result=assess(config,live,gap)
    assert result['eligible'] and result['reference_geometry_age_s']==8.
    assert not result['geometry_timestamp_restamped'] and live==before


def test_expired_geometry_is_not_renewed_by_fresh_identity(config):
    live,gap=evidence();live['source_age_s']=24.1
    assert not assess(config,live,gap)['eligible']


def test_stale_identity_cannot_use_a_fresh_complete_reference(config):
    live,gap=evidence();live.update(source_age_s=.2,identity_age_s=1.1)
    assert not assess(config,live,gap)['eligible']


def test_future_reference_age_is_rejected(config):
    live,gap=evidence();live['source_age_s']=-.1
    assert not assess(config,live,gap)['eligible']


def test_unassociated_current_depth_cannot_confirm_arrival(config):
    live,gap=evidence();gap['associated_with_target']=False
    assert not assess(config,live,gap)['eligible']


def test_confirmation_counts_actual_identity_sources_not_geometry_source(config):
    live,gap=evidence();confirmation=BasinConfirmation(config['development']['stage2_navigation']['v4'])
    assert not confirmation.update(88.7,True,assess(config,live,gap),live)
    live['identity_source_sequence']=890
    assert confirmation.update(89.3,True,assess(config,live,gap),live)
    assert confirmation.sources=={885,890} and live['source_sequence']==805 and live['source_time_s']==80.5


def test_one_identity_observation_does_not_become_two_by_waiting(config):
    live,gap=evidence();confirmation=BasinConfirmation(config['development']['stage2_navigation']['v4'])
    confirmation.update(88.7,True,assess(config,live,gap),live)
    assert not confirmation.update(89.3,True,assess(config,live,gap),live)
    assert confirmation.sources=={885}


def test_actual_basin_align_entry_uses_partial_identity_confirmation(config,monkeypatch):
    p=BasinArrivalPolicy(config,'sink')
    try:
        live,_=setup_align(p,monkeypatch,source_age=8.,distance=.2)
        live.update(source_sequence=805,source_time_s=2.,identity_source_sequence=885,
            identity_age_s=.2,current_complete=False)
        p._align(SimpleNamespace(time_s=10.,sequence=100),np.zeros(3),True)
        assert not p.terminal
        live.update(source_age_s=8.6,identity_source_sequence=890)
        p._align(SimpleNamespace(time_s=10.6,sequence=106),np.zeros(3),True)
        assert p.terminal and p.confirmation.sources=={885,890}
        assert p.live_target['source_sequence']==805 and p.live_target['source_time_s']==2.
    finally:p.shutdown()


def test_board_keeps_original_confirmation_contract(config):
    p=BasinArrivalPolicy(config,'board')
    try:assert type(p.confirmation) is Confirmation
    finally:p.shutdown()
