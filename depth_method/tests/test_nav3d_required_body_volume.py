"""Outside/touching voxels must not deny an otherwise proved padded body."""
import math
import numpy as np
from femto_dev.stage2_body import LayeredBodyChecker,positive_body_voxel_intersections,clip_rectangle
from test_nav3d_preemptive_observation import fixture


def test_top_boundary_is_covered_by_inside_voxel_without_requiring_outside_layer():
    p,g=fixture();boxes=p.checker.boxes;h=g.z_resolution/4
    top=max(b['center'][2]+b['size'][2]/2 for b in boxes)+g.config['robot']['obstacle_margin_m']
    points=np.array([[0.,0.,z] for z in [top-h,top+h,top+h-1e-8,top+h+1e-8]])
    result=positive_body_voxel_intersections(points,boxes,np.zeros(3),.04,g.resolution/8,h)
    assert result.tolist()==[True,False,True,False]


def test_rotated_corner_uses_world_axes_as_well_as_body_axes():
    boxes=[dict(center=[0.,0.,.5],size=[.2,.2,.2])];pose=np.array([0.,0.,math.pi/4]);h=.00625
    edge=.14*math.sqrt(2)+h
    points=np.array([[edge+1e-8,0.,.5],[edge-1e-8,0.,.5]])
    result=positive_body_voxel_intersections(points,boxes,pose,.04,h,.0125)
    assert result.tolist()==[False,True]


def test_four_centimeter_margin_is_preserved_for_points_outside_the_physical_body():
    boxes=[dict(center=[0.,0.,.5],size=[.2,.2,.2])]
    points=np.array([[.12,0.,.5],[.16,0.,.5]])
    assert positive_body_voxel_intersections(points,boxes,np.zeros(3),.04,.00625,.0125).tolist()==[True,False]


def test_sat_agrees_with_independent_polygon_clipping_for_random_rotated_bodies():
    p,g=fixture();rng=np.random.default_rng(71);xy=.00625;z=.0125;margin=.04
    for _ in range(10):
        pose=rng.uniform([-.2,-.2,-math.pi],[.2,.2,math.pi]);c,s=math.cos(pose[2]),math.sin(pose[2]);rotation=np.array([[c,-s],[s,c]])
        points=rng.uniform([-.8,-.8,0.],[.8,.8,1.2],size=(100,3));expected=[]
        for point in points:
            hit=False
            square=point[:2]+np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*xy
            for box in p.checker.boxes:
                center=np.asarray(box['center']);half=np.asarray(box['size'])/2+margin
                if min(point[2]+z,center[2]+half[2])<=max(point[2]-z,center[2]-half[2]):continue
                polygon=clip_rectangle((square-pose[:2])@rotation,center[:2]-half[:2],center[:2]+half[:2])
                if len(polygon)>=3:
                    area=abs(np.sum(polygon[:,0]*np.roll(polygon[:,1],-1)-polygon[:,1]*np.roll(polygon[:,0],-1)))/2
                    hit|=area>1e-16
            expected.append(hit)
        assert np.array_equal(positive_body_voxel_intersections(points,p.checker.boxes,pose,margin,xy,z),expected)


def boundary_fixture(monkeypatch):
    p,g=fixture();pose=np.array([.2649136059304661,-.07056782774434045,-.5618067815897366])
    cell=g.cells(np.array([.50625,.08125]));height=int(np.argmin(abs(g.z-1.075)));key=(*cell,height)
    g.free_at[key]=-np.inf;g.revision+=1
    monkeypatch.setattr(g,'fine_certified',lambda keys,points,*args,**kwargs:points[:,2]<=1.075)
    return g,pose,key


def test_recorded_door_counterexample_does_not_fill_unknown_map_to_certify_required_body(monkeypatch):
    g,pose,key=boundary_fixture(monkeypatch)
    settings=g.config['development']['stage2_navigation']['search']
    settings['positive_volume_fine_intersections']=False
    old=LayeredBodyChecker(g).assess(pose)
    assert not old['valid'] and np.any(old['missing_xyz'][:,2]>1.075)
    settings['positive_volume_fine_intersections']=True
    assert LayeredBodyChecker(g).assess(pose)['valid']
    assert not np.isfinite(g.free_at[key]) and not g.occupied[key]


def test_new_geometry_never_overrides_a_measured_occupied_coarse_cell(monkeypatch):
    g,pose,key=boundary_fixture(monkeypatch)
    g.config['development']['stage2_navigation']['search']['positive_volume_fine_intersections']=True
    g.occupied[key]=True;g.revision+=1
    report=LayeredBodyChecker(g).assess(pose)
    assert not report['valid'] and report['reason']=='measured_obstacle_in_3d_body_sweep'
