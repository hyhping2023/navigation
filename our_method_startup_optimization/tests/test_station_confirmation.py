"""Prototype boundary checks; the original closed-loop failure stays intact."""
import sys
from pathlib import Path
import json,math
import numpy as np
import pytest
from rgbnav.station_confirmation import StationConfirmation
from rgbnav.contracts import load_config


def config():return load_config(Path(__file__).parents[1]/'config/method_r16_final.json')


def view():
    return dict(center_xy=np.array([1.,0.]),normal_xy=np.array([-1.,0.]),heading_rad=0.,
        geometry_ready=True,center_complete=True,metric_certificate_id='same_original_geometry',metric_measurement_time_s=0.)


def observe(ledger,stamp,lateral,**changes):
    args=dict(visual_time_s=stamp,visual_valid=True,pose_good=True,velocity=[0.,0.],command=[0.,0.])
    args.update(changes)
    return ledger.observe(stamp,view(),[.5,lateral,math.atan2(-lateral,.5)],.5,**args)


def test_a_mask_detected_outside_the_original_axis_tolerance_clears_the_arrival_sequence():
    ledger=StationConfirmation(config()['front_alignment'])
    assert observe(ledger,1.,.038)
    assert not observe(ledger,1.3,.0408)
    assert ledger.records[-1]['reason']=='current_station_pose_outside_tolerance'
    assert not ledger.ready(1.4,'same_original_geometry')
    assert observe(ledger,1.6,.038) and not ledger.ready(1.6,'same_original_geometry')
    assert observe(ledger,1.9,.038) and ledger.ready(1.9,'same_original_geometry')


@pytest.mark.parametrize('changes',[dict(visual_time_s=.5),dict(visual_time_s=2.),
    dict(visual_valid=False),dict(pose_good=False),dict(velocity=[0.,.03]),dict(command=[.01,0.])])
def test_current_mask_and_stopped_verified_pose_are_required_for_each_check(changes):
    ledger=StationConfirmation(config()['front_alignment'])
    assert not observe(ledger,1.,0.,**changes)
    assert not ledger.ready(1.,'same_original_geometry')


def test_repeated_or_changed_certificate_cannot_supply_the_second_confirmation():
    ledger=StationConfirmation(config()['front_alignment']);assert observe(ledger,1.,0.)
    assert not observe(ledger,1.,0.)
    assert not ledger.ready(1.,'same_original_geometry')
    assert observe(ledger,1.3,0.)
    front=view();front['metric_certificate_id']='different'
    assert ledger.observe(1.6,front,[.5,0.,0.],.5,visual_time_s=1.6,
        visual_valid=True,pose_good=True,velocity=[0.,0.],command=[0.,0.])
    assert not ledger.ready(1.6,'different')


@pytest.mark.parametrize('corruption',['pose','velocity','center'])
def test_nonfinite_geometry_or_velocity_cannot_supply_an_arrival_confirmation(corruption):
    ledger=StationConfirmation(config()['front_alignment']);front=view();pose=np.array([.5,0.,0.]);velocity=np.zeros(2)
    if corruption=='pose':pose[1]=np.nan
    if corruption=='velocity':velocity[1]=np.nan
    if corruption=='center':front['center_xy'][1]=np.inf
    assert not ledger.observe(1.,front,pose,.5,visual_time_s=1.,visual_valid=True,
        pose_good=True,velocity=velocity,command=[0.,0.])
    assert ledger.records[-1]['reason']=='nonfinite_station_measurement'
    assert not ledger.ready(1.,'same_original_geometry')
