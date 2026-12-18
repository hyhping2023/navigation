"""Observed obstacle edges supply reachable support-front axis intersections."""
import math
import numpy as np
from scipy import ndimage
from .curvature_map import ArcChecker


def support_boundary_candidates(grid,pose,center,settings,*,axis=None,station_validator=None):
    known,occupied=grid.layers();free=known&~occupied
    # Connectivity is only a coarse filter. Exact rectangular sweeps and
    # braking remain mandatory in the route planner and execution controller.
    a,b,c,d=grid.config['robot']['footprint_xy_m']
    inscribed=min(-a,-b,c,d)+grid.motion_margin
    clearance=ndimage.distance_transform_edt(~occupied)*grid.resolution
    labels,_=ndimage.label(free&(clearance>=inscribed))
    cell=grid.cells(pose[:2])
    if not grid.inside(cell):return []
    component=int(labels[tuple(cell)])
    geometry_only=settings.get('geometry_before_station',False)
    if not component and not geometry_only:return []
    edge=occupied&ndimage.binary_dilation(free,structure=ndimage.generate_binary_structure(2,1))
    points=grid.xy(np.argwhere(edge))
    target=np.asarray(center,float)[:2]
    points=points[np.linalg.norm(points-target,axis=1)<=settings.get('support_search_radius_m',1.6)]
    if len(points)<6:return []
    points=points[np.argsort(np.linalg.norm(points-target,axis=1))]
    seeds=[]
    for point in points:
        if all(np.linalg.norm(point-seed)>=.16 for seed in seeds):seeds.append(point)
        if len(seeds)>=48:break
    checker=ArcChecker(grid);candidates=[]
    for seed in seeds:
        patch=points[np.linalg.norm(points-seed,axis=1)<=.4]
        if len(patch)<6:continue
        for _ in range(3):
            mean=patch.mean(0);delta=patch-mean
            _,vectors=np.linalg.eigh(delta.T@delta/len(patch));normal=vectors[:,0]
            residual=abs(delta@normal);trimmed=patch[residual<=.035]
            if len(trimmed)<6:break
            patch=trimmed
        if len(patch)<6:continue
        mean=patch.mean(0);delta=patch-mean
        _,vectors=np.linalg.eigh(delta.T@delta/len(patch));normal=vectors[:,0]
        tangent=np.array([-normal[1],normal[0]])
        rms=float(np.sqrt(np.mean((delta@normal)**2)))
        if np.ptp(patch@tangent)<.20 or rms>.025:continue
        for sign in (1.,-1.):
            n=normal*sign;tangent=np.array([-n[1],n[0]])
            offset=float(np.median(patch@n))
            depth=float(n@target-offset)
            if not -settings.get('support_search_radius_m',1.6)<=depth<=.22:continue
            # Keep a credible existing object axis. A side-panel normal that
            # disagrees with the exposed edge is replaced by its measured
            # supporting-front normal through the semantic target center.
            direction=n
            axis_preserved=False
            dot=float(np.asarray(axis['normal_xy'])@n) if axis is not None else 0.
            # A verified object axis cannot be replaced by an unrelated
            # obstacle corner. Intersect that SAME line, or keep inspecting.
            if axis is not None and (axis.get('geometry_ready') or dot>math.cos(.5)):
                if dot<=.2:continue
                direction=np.asarray(axis['normal_xy']);axis_preserved=True
                origin=np.asarray(axis['center_xy'])
            else:origin=target
            denominator=float(n@direction)
            intersection=origin+((offset-n@origin)/denominator)*direction
            lo,hi=np.quantile(patch@tangent,[0.,1.])
            extension=settings.get('edge_extension_m',.30)
            if not lo-extension<=tangent@intersection<=hi+extension:continue
            test=grid.cells(intersection+n*.15)
            if not grid.inside(test) or not free[tuple(test)]:continue
            # Intersection and station must lie on the SAME object middle
            # axis. A coarse raster edge may tilt relative to a credible
            # semantic axis; moving along that edge normal loses centering.
            heading=math.atan2(-direction[1],-direction[0])
            before=len(candidates)
            for distance in settings['standoffs_m']:
                station=intersection+float(distance)*direction;q=np.r_[station,heading]
                idx=grid.cells(station)
                if not grid.inside(idx) or labels[tuple(idx)]!=component:continue
                if not checker.batch_poses([q],require_known=True).all():continue
                if station_validator is not None and not station_validator(q):continue
                if any(np.linalg.norm(q[:2]-item['station'][:2])<.10 and abs(n@item['normal_xy'])>.98 for item in candidates):break
                cost=float(np.linalg.norm(station-pose[:2])+.25*abs(depth)+.3*(distance-settings['standoffs_m'][0]))
                candidates.append(dict(station=np.r_[q,cost],standoff_m=float(distance),
                    center_xy=intersection,normal_xy=direction.copy(),heading_rad=heading,
                    observed_edge_normal_xy=n.copy(),
                    object_center_xy=target.copy(),edge_points=len(patch),edge_width_m=float(np.ptp(patch@tangent)),
                    edge_rmse_m=rms,axis_direction_preserved=axis_preserved,
                    source='observed_C1_support_edge_axis_intersection',cost=cost))
                break
            if len(candidates)==before and geometry_only:
                # A measured surface hypothesis must survive an unavailable
                # parking footprint. This is observation geometry only; it
                # cannot authorize motion, capture or arrival on its own.
                distance=float(settings['standoffs_m'][0])
                station=intersection+distance*direction
                cost=float(np.linalg.norm(station-pose[:2])+.25*abs(depth))
                candidates.append(dict(station=np.r_[station,heading,cost],standoff_m=distance,
                    center_xy=intersection,normal_xy=direction.copy(),heading_rad=heading,
                    observed_edge_normal_xy=n.copy(),object_center_xy=target.copy(),
                    edge_points=len(patch),edge_width_m=float(np.ptp(patch@tangent)),
                    edge_rmse_m=rms,axis_direction_preserved=axis_preserved,
                    geometry_only_seed=True,source='observed_C1_support_edge_axis_intersection',cost=cost))
    return sorted(candidates,key=lambda item:item['cost'])[:12]


def target_view_goals(grid,pose,center,*,minimum_distance=.8,reserve_rotation=False,
                      checker_factory=None,minimum_travel=.3):
    """Known-free, target-directed inspection positions; never arrival goals."""
    checker=(checker_factory or ArcChecker)(grid);known,occupied=grid.layers();target=np.asarray(center)[:2]
    free=known&~occupied
    labels,_=ndimage.label(free)
    start=grid.cells(pose[:2])
    if not grid.inside(start) or labels[tuple(start)]==0:return np.empty((0,4))
    points=grid.xy(np.argwhere(labels==labels[tuple(start)])[::4])
    distance=np.linalg.norm(points-pose[:2],axis=1);remaining=np.linalg.norm(points-target,axis=1)
    valid=(distance>=minimum_travel)&(distance<=2.)&(remaining>=minimum_distance)
    rotations=None
    if reserve_rotation:
        a,b,c,d=grid.config['robot']['footprint_xy_m']
        radius=math.hypot(max(abs(a),abs(c))+checker.margin,
                          max(abs(b),abs(d))+checker.margin)+grid.resolution/math.sqrt(2)
        clearance=ndimage.distance_transform_edt(free)*grid.resolution
        if grid.config.get('active_exploration',{}).get('exact_observation_clearance'):
            from .rotation_clearance import RotationClearance
            rotations=RotationClearance(grid,checker)
            valid&=rotations.known[tuple(grid.cells(points).T)]
        else:valid&=clearance[tuple(grid.cells(points).T)]>=radius
    points=points[valid];remaining=remaining[valid]
    if not len(points):return np.empty((0,4))
    visits=grid.visits[tuple(grid.cells(points).T)]
    cost=remaining+.25*np.linalg.norm(points-pose[:2],axis=1)+.08*np.minimum(visits,10.)
    heading=np.arctan2(target[1]-points[:,1],target[0]-points[:,0])
    order=np.argsort(cost);selected=[]
    for index in order[:600]:
        q=np.r_[points[index],heading[index]]
        if any(np.linalg.norm(q[:2]-other[:2])<.25 for other in selected):continue
        if rotations is not None and not rotations.clear(q[:2]):continue
        if checker.batch_poses([q],require_known=True).all():selected.append(np.r_[q,cost[index]])
        if len(selected)>=12:break
    return np.asarray(selected).reshape(-1,4)
