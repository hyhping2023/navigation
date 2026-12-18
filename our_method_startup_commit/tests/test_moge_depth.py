import copy
from pathlib import Path
import numpy as np
import pytest
from rgbnav.contracts import load_config
from rgbnav.moge_depth import fixed_fov

ROOT=Path(__file__).parents[1]


def test_calibrated_camera_fov_is_resolution_invariant():
    camera=load_config(ROOT/'config/method_r16_final.json')['camera']
    assert fixed_fov(camera)==pytest.approx(87.,abs=1e-5)
    bigger=copy.deepcopy(camera);bigger['width']*=2;bigger['height']*=2
    bigger['K']=(np.diag([2.,2.,1.])@np.array(camera['K'])).tolist()
    assert fixed_fov(bigger)==pytest.approx(fixed_fov(camera),abs=1e-10)


@pytest.mark.parametrize('change',['principal_point','non_square_pixels','nonfinite'])
def test_unsupported_camera_is_not_silently_reinterpreted(change):
    camera=copy.deepcopy(load_config(ROOT/'config/method_r16_final.json')['camera'])
    if change=='principal_point':camera['K'][0][2]+=20
    elif change=='non_square_pixels':camera['K'][1][1]*=1.2
    else:camera['K'][0][0]=float('nan')
    with pytest.raises(ValueError,match='pinhole'):fixed_fov(camera)
