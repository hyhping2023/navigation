"""Fixed spatial proof tiles; occupied evidence is checked by the caller."""
from time import perf_counter
import math
import numpy as np
from .required_volume import clip_rectangle
from .volume_cover import polygon_area,prove_partition


def tiled_prisms(vertices,pitch=.05,z_step=.2):
    """Closed intersections cover the entire original positive-volume prism."""
    vertices=np.asarray(vertices,float);low,high=vertices.min(0),vertices.max(0)
    polygon=vertices[::2,:2]
    breaks=[low[2]]+[low[2]+k*z_step for k in range(1,int(math.ceil((high[2]-low[2])/z_step))) if low[2]+k*z_step<high[2]]+[high[2]]
    for i in range(int(np.floor(low[0]/pitch)),int(np.floor(high[0]/pitch))+1):
        for j in range(int(np.floor(low[1]/pitch)),int(np.floor(high[1]/pitch))+1):
            a=np.array([i,j])*pitch;b=np.array([i+1,j+1])*pitch
            clipped=clip_rectangle(polygon,a,b)
            if len(clipped)<3 or polygon_area(clipped)<=0:continue
            rectangle=np.array([[a[0],a[1]],[b[0],a[1]],[b[0],b[1]],[a[0],b[1]]])
            for z0,z1 in zip(breaks,breaks[1:]):
                if z1<=z0:continue
                exact=np.array([[*p,z] for p in clipped for z in [z0,z1]])
                tile=np.array([[*p,z] for p in rectangle for z in [z0,z1]])
                yield (i,j,float(z0),float(z1)),exact,tile


def box_vertices(low,high):
    return np.array([[x,y,z] for x,y in [(low[0],low[1]),(high[0],low[1]),(high[0],high[1]),(low[0],high[1])] for z in [low[2],high[2]]])


def intersect_box(vertices,low,high):
    z0=max(vertices[:,2].min(),low[2]);z1=min(vertices[:,2].max(),high[2])
    if z1<=z0:return None
    polygon=clip_rectangle(vertices[::2,:2],low[:2],high[:2])
    if len(polygon)<3 or polygon_area(polygon)<=0:return None
    return np.array([[*p,z] for p in polygon for z in [z0,z1]])


def prove_tile_intersection(proofs,grid,required,tile,stamp,budget,deadline,memo,level=0):
    """Refine fixed node boundaries; only required intersections need proofs.

    Original source witnesses attach to fixed child boxes, so completed work
    survives small changes to the requested body polygon and new source frames.
    Every reuse still checks source presence, age, budget and camera transform.
    """
    if perf_counter()>deadline:return dict(valid=False,pending=True)
    key=np.asarray(tile,np.float64).tobytes();proof=memo.get(key)
    if proof is None:
        proof=proofs.certify(grid,tile,stamp,budget)
        if len(memo)<4096:memo[key]=proof
    if proof['valid']:return dict(proof,covers_full_node=True)
    low,high=tile.min(0),tile.max(0);span=high-low;axis=int(np.argmax(span))
    if level>=12 or span[axis]<=.0125:
        result=prove_partition(proofs,grid,required,stamp,budget,deadline)
        return dict(result,covers_full_node=False)
    midpoint=(low[axis]+high[axis])/2;children=[];complete=True
    for side in [0,1]:
        a,b=low.copy(),high.copy()
        if side==0:b[axis]=midpoint
        else:a[axis]=midpoint
        part=intersect_box(required,a,b)
        if part is None:complete=False;continue
        child=box_vertices(a,b)
        result=prove_tile_intersection(proofs,grid,part,child,stamp,budget,deadline,memo,level+1)
        if not result['valid']:
            return dict(result,unproved_vertices_m=result.get('unproved_vertices_m',part.tolist()))
        complete&=bool(result.get('covers_full_node',False))
        children.append(dict(required_vertices_m=part.tolist(),
            proof_vertices_m=(child if result.get('covers_full_node',False) else part).tolist(),proof=result))
    if not children:return dict(valid=False,qualification='empty_fixed_partition_intersection')
    return dict(valid=True,qualification='complete_shared_spatial_partition',children=children,
                covers_full_node=complete,volume_only=True,free_voxel_written=False)


def prove_tiled(proofs,grid,vertices,stamp,budget,deadline,pitch,z_step,memo):
    records=[];full=0
    for key,exact,tile in tiled_prisms(vertices,pitch,z_step):
        if perf_counter()>deadline:return dict(valid=False,pending=True,checked_tiles=len(records))
        proof=prove_tile_intersection(proofs,grid,exact,tile,stamp,budget,deadline,memo)
        if proof['valid']:
            entire=bool(proof.get('covers_full_node',False));full+=int(entire)
            record=dict(required_vertices_m=exact.tolist(),proof_vertices_m=(tile if entire else exact).tolist(),proof=proof)
        else:
            return dict(proof,unproved_vertices_m=proof.get('unproved_vertices_m',exact.tolist()),checked_tiles=len(records))
        records.append(record)
    if not records:return dict(valid=False,qualification='empty_or_degenerate_tile_cover')
    return dict(valid=True,qualification='complete_fixed_spatial_tile_cover',tiles=records,
        tile_count=len(records),full_tile_hits=full,volume_only=True,free_voxel_written=False)
