"""Near-crop tracking retains an existing semantic identity and centerline."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from rgbnav.contracts import load_config
from rgbnav.geometry import base_from_camera, camera_intrinsics
from rgbnav.front_targets import FrontLandmark
from rgbnav.visual_tracking import projected_tracking_hint, associated_visual_tracks


@pytest.fixture
def setup():
    config=load_config(Path(__file__).parents[1]/'config/method_r16_final.json')
    mask=np.zeros((480,640),bool);mask[100:380,230:410]=True
    camera=base_from_camera(config['camera'])
    front=dict(center_xy=np.array([1.,0.]),normal_xy=np.array([-1.,0.]),
        geometry_ready=True,range_sensor_time_s=1.)
    return config,mask,camera,front


def hint(setup,**kwargs):
    c,m,cam,f=setup
    return projected_tracking_hint(m,cam,0.,cam,camera_intrinsics(c['camera']),f,1.,
        confirmed=kwargs.get('confirmed',True),maximum_age=kwargs.get('maximum_age',60.))


def test_same_camera_projection_preserves_classified_support(setup):
    h=hint(setup)
    assert h is not None
    assert np.array_equal(h['support_mask'],setup[1])
    assert h['semantic_source_time_s']==0.


@pytest.mark.parametrize('reason',['unconfirmed','expired','stale_plane','future_plane','behind_camera'])
def test_tracking_requires_causal_valid_metric_seed(setup,reason):
    args={}
    if reason=='unconfirmed':args['confirmed']=False
    if reason=='expired':args['maximum_age']=.5
    if reason=='stale_plane':setup[3]['range_sensor_time_s']=.5
    if reason=='future_plane':setup[3]['range_sensor_time_s']=2.
    if reason=='behind_camera':setup[3]['center_xy']=np.array([-1.,0.])
    assert hint(setup,**args) is None


def test_visual_prompt_filters_weak_or_unassociated_masks(setup):
    h=hint(setup);mask=setup[1]
    wrong=np.roll(mask,210,axis=1)
    tracks=associated_visual_tracks([dict(mask=mask,score=.96),dict(mask=mask,score=.6),
        dict(mask=wrong,score=.99)],h,'fridge')
    assert len(tracks)==1 and tracks[0]['tracking_only']
    assert tracks[0]['semantic_source_time_s']==0.
    assert associated_visual_tracks(tracks,{**h,'confirmed_seed':False},'fridge')==[]


def test_tracked_partial_mask_cannot_create_landmark_or_shift_axis_seed(setup):
    c,mask,camera,front=setup
    geometry=SimpleNamespace(tracked=True,map_from_camera=camera,
        depth_m=np.ones((480,640),np.float32))
    track=associated_visual_tracks([dict(mask=mask,score=.96)],hint(setup),'fridge')[0]
    target=FrontLandmark(c);target.update([track],geometry,1.)
    assert target.center is None and not target.accepted_for_station(1.)
    target.landmark=np.array([1.,0.,1.]);target.confirmed_at=0.
    target.record_visual(mask,geometry,0.,'depth_associated_RGB')
    seed=target.semantic_mask.copy();center=target.center.copy()
    target.update([track],geometry,1.)
    assert target.accepted_for_station(1.)
    assert target.last_seen<0. and target.visual_last_seen==1.
    assert target.visual_match_kind=='causal_visual_prompt_track'
    assert not target.visual_horizontal_complete
    assert np.array_equal(target.center,center) and np.array_equal(target.semantic_mask,seed)
    assert target.semantic_source_time==0. and len(target.front_memory.samples)==0
