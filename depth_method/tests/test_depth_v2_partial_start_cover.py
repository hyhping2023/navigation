"""The fixed certificate applies to contained parts, never to a moving domain."""
from types import SimpleNamespace
import numpy as np
import pytest
from rgbd_v2.required_volume import occupied_status
from test_depth_v2_forward_handoff import prism
from test_depth_v2_start_veto_rebuild import fixture


def setup():
    g,veto=fixture()
    g.config['development']['stage2_navigation']['depth_v2']['partial_verified_start_cover']=True
    g.occupied=np.ones((1,1,1),bool)
    g.height_slices=SimpleNamespace(complete=False,revision=0,intersect=lambda *args:None)
    g.occupied_envelopes={0:dict(low=[-.4,.1,0.],high=[-.3,.2,.031])}
    part=dict(index=np.array([0,0,0]),flat=0,vertices=prism(-.39,-.35,.15,.19,.02,.05))
    return g,veto,part


def test_contained_part_uses_complete_certificate_after_fine_index_overflow():
    g,_,part=setup()
    assert occupied_status(g,part,np.zeros(3))[0]=='VERIFIED_START_CLEARANCE'
    g.config['development']['stage2_navigation']['depth_v2']['partial_verified_start_cover']=False
    assert occupied_status(g,part,np.zeros(3))[0]=='UNCERTAINTY_OVERLAP'


def test_new_measured_point_vetoes_partial_certificate():
    g,veto,part=setup();veto.update(g,[[-.37,.17,.025]],1);veto.finish(g)
    assert occupied_status(g,part,np.zeros(3))[0]=='UNCERTAINTY_OVERLAP'


@pytest.mark.parametrize('change',['outside','low_height','moved_anchor','geometry_epoch','history_lost'])
def test_uncovered_or_incomplete_evidence_never_inherits_start_clearance(change):
    g,veto,part=setup()
    if change=='outside':part['vertices'][:,0]-=.4;g.occupied_envelopes[0]=dict(low=[-.8,.1,0.],high=[-.7,.2,.031])
    if change=='low_height':part['vertices'][:,2]-=.01
    anchor=np.array([.1,0,0]) if change=='moved_anchor' else np.zeros(3)
    if change=='geometry_epoch':g.geometry_epoch+=1
    if change=='history_lost':
        g.geometry_epoch+=1;g.sources=[];veto.begin_rebuild(g);veto.finish(g)
    assert occupied_status(g,part,anchor)[0]!='VERIFIED_START_CLEARANCE'
