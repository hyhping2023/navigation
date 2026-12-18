"""Exact padded-body/voxel intersections and source-backed volume certificates."""
import numpy as np
from femto_dev.stage2_body import clip_rectangle
from .occupied_refinement import envelope_intersects_prism
from .body_model import BodyModel


def required_parts(grid,boxes,pose,indices):
    pose=np.asarray(pose,float);c,s=np.cos(pose[2]),np.sin(pose[2]);rot=np.array([[c,-s],[s,c]])
    margin=grid.config['robot']['obstacle_margin_m']
    model=BodyModel.from_config(grid.config)
    for index in indices:
        cell_low=np.r_[grid.origin+index[:2]*grid.resolution,grid.p['z_min_m']+index[2]*grid.z_resolution]
        cell_high=cell_low+[grid.resolution,grid.resolution,grid.z_resolution]
        square=np.array([[cell_low[0],cell_low[1]],[cell_high[0],cell_low[1]],
                         [cell_high[0],cell_high[1]],[cell_low[0],cell_high[1]]])
        for i,box in enumerate(boxes):
            center=np.asarray(box['center']);half=np.asarray(box['size'])/2+margin
            zlow,zhigh=model.z_bounds(model.boxes[i])
            low=max(cell_low[2],zlow);high=min(cell_high[2],zhigh)
            if high<=low:continue
            polygon=clip_rectangle((square-pose[:2])@rot,center[:2]-half[:2],center[:2]+half[:2])
            if len(polygon)<3:continue
            area=abs(np.sum(polygon[:,0]*np.roll(polygon[:,1],-1)-polygon[:,1]*np.roll(polygon[:,0],-1)))/2
            if area<=0:continue
            polygon=polygon@rot.T+pose[:2]
            vertices=np.array([[*p,z] for p in polygon for z in [low,high]])
            yield dict(index=np.asarray(index),flat=int(np.ravel_multi_index(tuple(index),grid.occupied.shape)),
                       layer=box.get('name',f'body_{i}'),vertices=vertices,cell_low=cell_low,cell_high=cell_high)


def inside_fixed_prior(grid,vertices,anchor):
    if anchor is None:return False
    from .start_certificate import contains
    if contains(grid.config,vertices,anchor):return True
    low,high=grid.config['development']['stage2_navigation']['start_prior_z_bounds_m']
    return bool((vertices[:,2]>=low-1e-12).all() and (vertices[:,2]<=high+1e-12).all() and
                (np.linalg.norm(vertices[:,:2]-np.asarray(anchor)[:2],axis=1)<=grid.dev['cleared_start_radius_m']+1e-12).all())


def inside_physical_body(grid,vertices):
    pose=grid.current_pose;c,s=np.cos(pose[2]),np.sin(pose[2]);rot=np.array([[c,-s],[s,c]])
    local=vertices.copy();local[:,:2]=(vertices[:,:2]-pose[:2])@rot
    return any((abs(local-np.asarray(b['center']))<=np.asarray(b['size'])/2+1e-12).all()
               for b in grid.config['robot']['collision_boxes_base'])


def occupied_status(grid,part,anchor=None):
    if not grid.occupied[tuple(part['index'])]:return 'NO_COARSE_OCCUPANCY',None
    settings=grid.config['development']['stage2_navigation'].get('depth_v2',{})
    if settings.get('partial_verified_start_cover',False):
        from .start_certificate import contains,complete_nominal_empty
        # The fixed certificate also covers a contained part when the rest
        # of the body has left it. This requires the complete all-return
        # obstacle veto, independently of bounded fine-index capacity.
        if contains(grid.config,part['vertices'],anchor) and complete_nominal_empty(grid,anchor):
            return 'VERIFIED_START_CLEARANCE',dict(independently_verified_empty_volume=True,
                complete_all_return_nominal_veto=True,measurement_error_model_unchanged=True,
                fixed_certificate_partial_body=True,free_map_written=False)
    slices=getattr(grid,'height_slices',None)
    store=getattr(grid,'occupied_envelopes',None)
    envelope=None if store is None else store.get(part['flat'])
    # A complete accumulated envelope is a cheap conservative negative test.
    # In particular, a floor envelope ending at 2 mm cannot touch a prism
    # beginning at 20 mm. Source-index mutations invalidate this shortcut.
    optimization=grid.config['development']['stage2_navigation'].get('depth_v2',{}).get('navigation_optimization',{})
    if (optimization.get('broad_envelope_rejection_before_raw_points',False) and slices is not None and
            getattr(grid,'complete_envelope_slice_revision',None)==slices.revision and envelope is not None and
            not envelope_intersects_prism(envelope['low'],envelope['high'],part['vertices'])):
        return 'COARSE_OVERLAP_ONLY',None
    if slices is not None:
        hit=slices.intersect(part['index'],part['vertices'])
        if hit is not None:
            if hit.get('kind')=='MEASUREMENT_UNCERTAINTY' and slices.complete:
                from .start_certificate import contains
                if contains(grid.config,part['vertices'],anchor):
                    return 'VERIFIED_START_CLEARANCE',dict(hit,
                        independently_verified_empty_volume=True,measurement_error_model_unchanged=True)
            return 'UNCERTAINTY_OVERLAP',hit
        if slices.complete and slices.covers_height(part['vertices'][:,2].min(),part['vertices'][:,2].max()):return 'COARSE_OVERLAP_ONLY',None
    if envelope is None:return 'OCCUPIED_DETAILS_UNAVAILABLE',None
    return ('UNCERTAINTY_OVERLAP' if envelope_intersects_prism(envelope['low'],envelope['high'],part['vertices'])
            else 'COARSE_OVERLAP_ONLY'),envelope


def subdivide_prism(vertices,resolution):
    """Closed sub-prisms cover the original prism; none becomes a map label."""
    polygon=vertices[::2,:2];low=vertices.min(0);high=vertices.max(0)
    counts=np.maximum(1,np.ceil((high-low)/resolution).astype(int))
    for i in range(int(counts[0])):
        for j in range(int(counts[1])):
            a=low[:2]+[i*resolution,j*resolution]
            b=np.minimum(high[:2],a+resolution)
            clipped=clip_rectangle(polygon,a,b)
            if len(clipped)<3:continue
            area=abs(np.sum(clipped[:,0]*np.roll(clipped[:,1],-1)-clipped[:,1]*np.roll(clipped[:,0],-1)))/2
            if area<=0:continue
            for k in range(int(counts[2])):
                z0=low[2]+k*resolution;z1=min(high[2],z0+resolution)
                if z1>z0:yield np.array([[*p,z] for p in clipped for z in [z0,z1]])
