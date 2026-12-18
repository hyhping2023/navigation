"""A stable measured docking edge is distinct from inferred appliance depth."""
from pathlib import Path
from types import SimpleNamespace
import copy

import numpy as np

from rgbnav.contracts import load_config
from rgbnav.practical_navigator import PracticalNavigator
from rgbnav.support_consistency import support_consistency
from test_practical_motion import free_grid,geometry


def samples(*,moving_edge=False,stationary=False):
    return [dict(source_time_s=t,center_xy=np.array([1.,.3*k if moving_edge else .01*k]),
                 normal_xy=np.array([-1.,0.]),camera_xy=np.array([0.,0. if stationary else .2*k]))
            for k,t in enumerate((0.,.5,1.))]


def test_independent_views_confirm_a_stable_measured_support_edge():
    proof=support_consistency(samples(),[1.,.02],[-1.,0.],1.)
    assert proof['passed'] and proof['camera_tangential_baseline_m']>=.4


def test_foreground_intersection_sliding_with_camera_does_not_confirm():
    assert not support_consistency(samples(moving_edge=True),[1.,.6],[-1.,0.],1.)['passed']
    assert not support_consistency(samples(stationary=True),[1.,.02],[-1.,0.],1.)['passed']


def test_reused_stale_or_future_images_cannot_fabricate_support_confirmation():
    source=samples()
    for sample in source:sample['source_time_s']=.5
    assert not support_consistency(source,[1.,.02],[-1.,0.],1.)['passed']
    assert not support_consistency(samples(),[1.,.02],[-1.,0.],30.)['passed']
    assert not support_consistency(samples(),[1.,.02],[-1.,0.],.4)['passed']


