"""Real target-centered polling entry must deliver same-image faucet landmarks."""
from types import SimpleNamespace
import numpy as np
import pytest
from rgbd_v4.policy import TargetCenteredPolicy

@pytest.mark.parametrize('allowed',[True,False])
def test_actual_semantic_entry_forwards_only_current_epoch_faucet(allowed):
 frame=SimpleNamespace(sequence=10,time_s=1.);landmarks=[dict(mask=np.ones((4,4),bool),score=.9,label='faucet')]
 source=SimpleNamespace(frame=frame,task_epoch=3 if allowed else 2,category='sink',anchor=0,odom_pose=(0.,0.,0.))
 result=dict(source=source,detections=[],identity_landmarks=landmarks,relevance_scores={})
 seen=[];target=SimpleNamespace(faucet_calibration=None,identity_landmarks=None)
 target.update_native=lambda *a,**kw:seen.append(target.identity_landmarks)
 owner=SimpleNamespace(semantic_worker=SimpleNamespace(poll=lambda:[result]),v3={'semantic_max_source_age_s':2.,'semantic_period_s':.5},
  atlas=SimpleNamespace(observe=lambda *a:None,coverage=lambda *a:np.ones(1,bool)),epoch=3,category='sink',target=target,
  bearing_guide=SimpleNamespace(observe=lambda *a:None),odometry=SimpleNamespace(source_pose=lambda *a:np.zeros(3)),semantic_records=[],semantic_last_submission=1.)
 TargetCenteredPolicy.update_semantics(owner,frame,np.zeros(3))
 assert bool(seen)==allowed
 if allowed:assert seen[0]==(10,1.,landmarks)
 else:assert target.identity_landmarks is None

def test_faucet_tracking_implementation_not_revised():
 from pathlib import Path
 from rgbd_v4 import faucet_entry_policy as m
 import ast
 p=Path(m.__file__);parent=p.with_name('faucet_policy.py')
 a=p.read_text().replace('FaucetEntryPolicy','FaucetPolicy').replace('v25','v24')
 assert ast.dump(ast.parse(a))==ast.dump(ast.parse(parent.read_text()))
