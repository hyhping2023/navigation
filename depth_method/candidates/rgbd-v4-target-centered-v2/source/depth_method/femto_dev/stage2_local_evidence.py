"""Query-local free proofs after graph correction, from original depth only.

Historical returns are reprojected eagerly as occupied. Historical freedom is
rechecked only for requested voxel volumes. Neither a graph transform nor a
cache lookup supplies a new observation timestamp or clears an obstacle.
"""
import math
from collections import OrderedDict
import numpy as np
from .three_stage import inside_boxes
from rgbdnav.contracts import base_from_optical,pose_matrix,project_depth,transform
from rgbdnav.planning import wrap


def return_indices(grid,depth,pose):
    if hasattr(grid,'depth_v2_return_indices'):
        return grid.depth_v2_return_indices(depth,pose)
    optical=project_depth(depth,grid.camera,stride=grid.p['obstacle_pixel_stride'])
    optical=optical[optical[:,2]<=grid.p['integration_max_depth_m']]
    if not len(optical):return np.empty(0,np.int64)
    extrinsic=base_from_optical(grid.camera)
    optical=optical[~inside_boxes(transform(optical,extrinsic),grid.config['robot']['collision_boxes_base'])]
    if not len(optical):return np.empty(0,np.int64)
    error=grid.p['depth_error_constant_m']+grid.p['depth_error_quadratic_m']*optical[:,2]**2
    world_from_camera=pose_matrix(pose)@extrinsic;ids=[]
    for fraction in np.linspace(-1,1,5):
        hits=transform(optical*(1+fraction*error/optical[:,2])[:,None],world_from_camera)
        cells=grid.cells(hits[:,:2]);z=np.floor((hits[:,2]-grid.p['z_min_m'])/grid.z_resolution).astype(int)
        good=grid.inside(cells)&(z>=0)&(z<len(grid.z))
        ids.append(np.ravel_multi_index((cells[good,0],cells[good,1],z[good]),grid.occupied.shape))
    return np.unique(np.concatenate(ids))


def rebuild_history(grid):
    """Re-express measured returns and provenance; defer full-volume free tests."""
    grid.lazy_history_active=True
    for source in grid.sources:
        pose=np.asarray(grid.slam.source_pose(source.anchor_id,source.odom_pose))
        if grid.last_pose is not None:
            grid.pose_budget+=np.linalg.norm(pose[:2]-grid.last_pose[:2])*.01+abs(wrap(pose[2]-grid.last_pose[2]))*.001
        grid.last_pose=pose.copy();grid.current_pose=pose.copy();grid.time=source.time_s
        camera_from_map=np.linalg.inv(pose_matrix(pose)@base_from_optical(grid.camera))
        grid.archive.append((source.time_s,float(grid.pose_budget),source.sequence,camera_from_map,source.depth))
        ids=return_indices(grid,source.depth,pose)
        grid.occupied.ravel()[ids]=True
        grid.lazy_last_hit_sequence.ravel()[ids]=source.sequence
    grid.archive=grid.archive[-grid.evidence['maximum_sources']:]


def free_voxels(grid,stamp=None,budget=None):
    stamp=grid.time if stamp is None else stamp;budget=grid.pose_budget if budget is None else budget
    result=(stamp-grid.free_at<=grid.p['free_age_s'])&~grid.occupied
    if grid.lazy_coarse_certificates:
        ids=np.fromiter(grid.lazy_coarse_certificates,dtype=np.int64)
        witnesses=np.asarray(list(grid.lazy_coarse_certificates.values()))
        good=((stamp-witnesses[:,0]<=grid.dev['static_memory_max_s'])&
              (budget-witnesses[:,1]<=grid.dev['static_pose_budget_m']))
        result.ravel()[ids[good]]=~grid.occupied.ravel()[ids[good]]
    return result


def qualify_coarse(grid,indices,stamp=None,budget=None):
    """One recent OR two qualified original full-voxel depth proofs."""
    indices=np.asarray(indices,int).reshape(-1,3)
    stamp=grid.time if stamp is None else stamp;budget=grid.pose_budget if budget is None else budget
    flat=np.ravel_multi_index(tuple(indices.T),grid.occupied.shape)
    occupied=grid.occupied.ravel()[flat]
    result=(stamp-grid.free_at.ravel()[flat]<=grid.p['free_age_s'])&~occupied
    for i,key in enumerate(flat):
        witness=grid.lazy_coarse_certificates.get(int(key))
        if witness is not None and stamp-witness[0]<=grid.dev['static_memory_max_s'] and budget-witness[1]<=grid.dev['static_pose_budget_m']:
            result[i]=not occupied[i]
    needed=np.flatnonzero(~result&~occupied)
    if not len(needed):return result
    flags=bytes((int(stamp-source[0]<=grid.p['free_age_s'])|
        (2*int(stamp-source[0]<=grid.dev['static_memory_max_s'] and budget-source[1]<=grid.dev['static_pose_budget_m']))) for source in grid.archive)
    if grid.lazy_negative_revision!=grid.revision:
        grid.lazy_negative_contexts.clear();grid.lazy_negative_revision=grid.revision
    rejected=grid.lazy_negative_contexts.setdefault(flags,set())
    grid.lazy_negative_contexts.move_to_end(flags)
    while len(grid.lazy_negative_contexts)>16:grid.lazy_negative_contexts.popitem(last=False)
    needed=np.asarray([i for i in needed if int(flat[i]) not in rejected],int)
    if not len(needed):return result
    points=np.column_stack((grid.xy(indices[needed,:2]),grid.z[indices[needed,2]]))
    counts=np.zeros(len(needed),int);completed=np.zeros(len(needed),bool)
    for entry,flag in reversed(list(zip(grid.archive,flags))):
        if not flag:continue
        pending=np.flatnonzero(~completed)
        if not len(pending):break
        timestamp,source_budget,sequence,camera_from_map,depth=entry
        good=grid.rectangle_cache.proof(points[pending],camera_from_map,depth,grid.camera,
            grid.p,grid.resolution,grid.z_resolution,sequence)
        selected=pending[good]
        if flag&2:counts[selected]+=1
        finished=selected if flag&1 else selected[counts[selected]>=grid.dev['static_min_observations']]
        for local in finished:
            index=needed[local];key=int(flat[index]);result[index]=True;completed[local]=True
            if flag&1:
                # This is one recent observation, not a fabricated repeated
                # static certificate using an unrelated old seen counter.
                grid.free_at.ravel()[key]=timestamp;grid.seen.ravel()[key]=1
                grid.source_budget.ravel()[key]=source_budget;grid.source_sequence.ravel()[key]=sequence
            else:
                if key in grid.lazy_coarse_certificates or len(grid.lazy_coarse_certificates)<200000:
                    grid.lazy_coarse_certificates[key]=(timestamp,source_budget)
                grid.free_at.ravel()[key]=timestamp;grid.seen.ravel()[key]=counts[local]
                grid.source_budget.ravel()[key]=source_budget;grid.source_sequence.ravel()[key]=sequence
    rejected.update(int(flat[needed[i]]) for i in np.flatnonzero(~completed))
    if len(rejected)>100000:rejected.clear()
    grid.lazy_coarse_queries+=len(needed)
    return result


def qualify_occupied(grid,indices):
    """Clear only after four chronological whole-volume proofs after last hit."""
    indices=np.asarray(indices,int).reshape(-1,3)
    flat=np.unique(np.ravel_multi_index(tuple(indices.T),grid.occupied.shape))
    flat=flat[grid.occupied.ravel()[flat]]
    if not len(flat):return
    signature=(grid.revision,grid.archive[-1][2] if grid.archive else -1)
    if signature!=grid.lazy_clear_query_revision:
        grid.lazy_clear_rejected.clear();grid.lazy_clear_query_revision=signature
    flat=np.asarray([key for key in flat if int(key) not in grid.lazy_clear_rejected],np.int64)
    if not len(flat):return
    xyz=np.column_stack(np.unravel_index(flat,grid.occupied.shape))
    points=np.column_stack((grid.xy(xyz[:,:2]),grid.z[xyz[:,2]]))
    latest=grid.lazy_last_hit_sequence.ravel()[flat]
    counts=np.zeros(len(flat),int);last=np.full(len(flat),-math.inf);cleared=np.zeros(len(flat),bool)
    for timestamp,_,sequence,camera_from_map,depth in grid.archive:
        pending=np.flatnonzero((sequence>latest)&~cleared)
        if not len(pending):continue
        good=grid.rectangle_cache.proof(points[pending],camera_from_map,depth,grid.camera,
            grid.p,grid.resolution,grid.z_resolution,sequence)
        counts[pending[~good]]=0
        selected=pending[good&(timestamp-last[pending]>=grid.evidence['independent_clear_interval_s']-1e-8)]
        counts[selected]+=1;last[selected]=timestamp
        cleared|=counts>=grid.evidence['obstacle_clear_observations']
    if cleared.any():
        ids=flat[cleared];grid.occupied.ravel()[ids]=False
        grid.clear_count.ravel()[ids]=grid.evidence['obstacle_clear_observations']
        grid.clear_last.ravel()[ids]=last[cleared]
        grid.lazy_history_cleared+=len(ids);grid.revision+=1
    grid.lazy_clear_rejected.update(map(int,flat[~cleared]))
