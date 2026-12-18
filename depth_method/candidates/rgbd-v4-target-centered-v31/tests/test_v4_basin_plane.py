import math
import numpy as np
from rgbd_v4.basin_plane import fit_basin_orientation


def wall(yaw=0.,slope=0.):
    y,z=np.meshgrid(np.linspace(-.35,.35,30),np.linspace(.6,.9,15))
    p=np.column_stack([1.5+slope*z.ravel(),y.ravel(),z.ravel()])
    c,s=math.cos(yaw),math.sin(yaw);p[:,:2]=p[:,:2]@np.array([[c,s],[-s,c]])
    return p


def test_vertical_front_wall_has_inward_heading():
    fit=fit_basin_orientation(wall(),.01,20)
    assert abs(fit['yaw'])<1e-8 and fit['points']==450
    assert not fit['free_space_authority']


def test_tapered_wall_does_not_tilt_the_horizontal_heading():
    fit=fit_basin_orientation(wall(slope=.6),.01,20)
    assert abs(fit['normal'][2])>.4 and abs(fit['yaw'])<1e-8


def test_ground_heading_transforms_with_measured_wall():
    fit=fit_basin_orientation(wall(.7,.6),.01,20)
    assert abs(fit['yaw']-.7)<1e-8


def test_horizontal_interior_does_not_replace_dominant_wall():
    x,y=np.meshgrid(np.linspace(1.2,1.8,20),np.linspace(-.3,.3,20))
    floor=np.column_stack([x.ravel(),y.ravel(),np.full(x.size,.6)])
    fit=fit_basin_orientation(np.vstack([wall(.2,.3),floor]),.01,20)
    assert abs(fit['yaw']-.2)<.01


def test_nonfinite_insufficient_and_degenerate_data_do_not_give_direction():
    for points in [np.ones((19,3)),np.full((50,3),np.nan),np.ones((100,3))]:
        assert fit_basin_orientation(points,.01,20) is None


def test_horizontal_plane_alone_does_not_give_heading():
    x,y=np.meshgrid(np.linspace(1.,2.,20),np.linspace(-.3,.3,20))
    points=np.column_stack([x.ravel(),y.ravel(),np.full(x.size,.6)])
    assert fit_basin_orientation(points,.01,20) is None
