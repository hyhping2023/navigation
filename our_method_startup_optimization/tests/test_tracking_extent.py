"""A larger full object can contain the old seed; adjacent objects cannot."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from rgbnav.contracts import load_config
from rgbnav.geometry import base_from_camera
from rgbnav.visual_tracking import associated_visual_tracks,valid_visual_track
from rgbnav.front_targets import FrontLandmark


def masks():
    support=np.zeros((480,640),bool);support[100:200,270:370]=True
    full=np.zeros_like(support);full[90:220,270:370]=True
    hint=dict(support_mask=support,confirmed_seed=True,semantic_source_time_s=0.,maximum_seed_age_s=60.)
    return support,full,hint


def test_bounded_full_mask_keeps_actual_overlap_without_moving_the_semantic_seed():
    support,full,hint=masks();candidate=dict(mask=full,score=.9)
    assert associated_visual_tracks([candidate],hint,'toaster')==[]
    tracks=associated_visual_tracks([candidate],hint,'toaster',allow_extent_growth=True)
    assert len(tracks)==1
    d=tracks[0];assert .76<d['tracking_support_overlap']<.78
    assert d['tracking_seed_coverage']==1. and d['tracking_area_ratio']==pytest.approx(1.3)
    cfg=load_config(Path(__file__).parents[1]/'config/method_r16_final.json')
    target=FrontLandmark(cfg);target.landmark=np.array([1.,0.,1.]);target.confirmed_at=0.
    geometry=SimpleNamespace(tracked=True,map_from_camera=base_from_camera(cfg['camera']),depth_m=np.ones((480,640),np.float32))
    target.record_visual(support,geometry,0.,'depth_associated_RGB');center=target.center.copy()
    target.update(tracks,geometry,1.)
    assert target.accepted_for_station(1.) and target.visual_match_kind=='causal_visual_prompt_track'
    assert np.array_equal(target.semantic_mask,support) and np.array_equal(target.center,center)
    assert target.semantic_source_time==0. and not target.visual_horizontal_complete
    saved=target.visual_snapshot();assert np.array_equal(saved['source_tracking_support_mask'],support)
    assert np.array_equal(saved['source_visual_mask'],full)


@pytest.mark.parametrize('invalid',['adjacent','whole_cabinet','partial_seed','weak_score','missing_metrics','feature_disabled'])
def test_extent_rule_rejects_unrelated_large_or_weak_observations(invalid):
    support,full,hint=masks();mask=full.copy();score=.9
    if invalid=='adjacent':mask=np.roll(mask,150,axis=1)
    if invalid=='whole_cabinet':mask[:]=True
    if invalid=='partial_seed':mask[:,:300]=False
    if invalid=='weak_score':score=.69
    if invalid=='missing_metrics':
        assert not valid_visual_track(dict(tracking_support_overlap=.76,score=.9,
            tracking_association_rule='bounded_full_mask_covers_classified_seed'),allow_extent_growth=True)
        return
    assert not associated_visual_tracks([dict(mask=mask,score=score)],hint,'toaster',
        allow_extent_growth=invalid!='feature_disabled')
