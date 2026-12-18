"""Reject a coherent sparse alias without discarding a finer measured fit."""
import numpy as np
import pytest
from test_v3_circular_navigation import config,policy
import rgbd_v3.localization as module


def run(policy,monkeypatch,measurements):
    slam=policy.odometry;source_depth=object();slam.depth_reference=source_depth;calls=[]
    def samples(depth,camera,extrinsic,stride):
        points=np.zeros((100,3));points[:,0]=stride;points[:,1]=depth is source_depth
        return points,np.ones_like(points)
    def fit(source,target,normals):
        stride=int(source[0,0]);forward=bool(source[0,1]);calls.append((stride,forward))
        item=measurements.get(stride)
        if item is None:return None
        delta=item['translation'] if forward else -item['translation']+item.get('cycle',0.)
        return np.eye(2),np.array([delta,0.]),100,item.get('residual',.0001)
    monkeypatch.setattr(module,'sparse_surface_samples',samples)
    monkeypatch.setattr(module,'fit_depth_se2_clouds',fit)
    result=slam.depth_motion_fit(object())
    return result,slam.depth_motion_diagnostic,calls


def test_two_agreeing_scales_return_finer_fit_without_unneeded_densification(policy,monkeypatch):
    result,diagnostic,calls=run(policy,monkeypatch,{6:dict(translation=.002),4:dict(translation=.001)})
    assert result[1][0]==.001 and diagnostic['consensus_strides']==[6,4]
    assert {stride for stride,_ in calls}=={6,4}


def test_bidirectionally_consistent_sparse_alias_loses_to_fine_consensus(policy,monkeypatch):
    result,diagnostic,calls=run(policy,monkeypatch,{
        6:dict(translation=.0328),4:dict(translation=.007,cycle=.013),
        3:dict(translation=.00088),2:dict(translation=.00082)})
    assert result[1][0]==.00082 and diagnostic['consensus_strides']==[3,2]
    assert diagnostic['attempts'][0]['accepted']  # A good cycle alone is insufficient.
    assert not diagnostic['attempts'][1]['accepted']


@pytest.mark.parametrize('measurements',[
    {},{6:dict(translation=.03)},
    {6:dict(translation=.01),4:dict(translation=.04),3:dict(translation=.07),2:dict(translation=.10)}])
def test_no_cross_scale_support_rejects_without_averaging(policy,monkeypatch,measurements):
    result,diagnostic,calls=run(policy,monkeypatch,measurements)
    assert result is None and diagnostic['status']=='no_bidirectional_multiscale_depth_consensus'


def test_original_reverse_cycle_gate_still_applies_before_consensus(policy,monkeypatch):
    result,diagnostic,calls=run(policy,monkeypatch,{
        6:dict(translation=.002,cycle=.02),4:dict(translation=.002),3:dict(translation=.001)})
    assert result[1][0]==.001 and diagnostic['consensus_strides']==[4,3]


def test_original_depth_residual_gate_still_applies_before_consensus(policy,monkeypatch):
    result,diagnostic,calls=run(policy,monkeypatch,{
        6:dict(translation=.002,residual=.008),4:dict(translation=.002),3:dict(translation=.001)})
    assert result[1][0]==.001 and diagnostic['consensus_strides']==[4,3]


def test_consistent_measured_translation_is_not_replaced_by_zero_or_command(policy,monkeypatch):
    result,diagnostic,calls=run(policy,monkeypatch,{6:dict(translation=.045),4:dict(translation=.044)})
    assert result[1][0]==.044 and diagnostic['consensus_strides']==[6,4]
