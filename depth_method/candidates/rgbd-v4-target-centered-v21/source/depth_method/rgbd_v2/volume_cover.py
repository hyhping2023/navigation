"""Cover exact padded boxes with fixed prior, current body and measured prisms."""
from time import perf_counter
import numpy as np
from .start_certificate import certificate,contains
from .proof_cache import VolumeProofCache
from .contracts import State


def polygon_area(polygon):
    if len(polygon)<3:return 0.
    p=np.asarray(polygon,float);q=p-p[0]
    return abs(np.sum(q[:,0]*np.roll(q[:,1],-1)-q[:,1]*np.roll(q[:,0],-1)))/2


def clip_halfplane(polygon,first,last,inside=True):
    polygon=np.asarray(polygon,float).reshape(-1,2)
    if not len(polygon):return polygon
    edge=last-first
    values=edge[0]*(polygon[:,1]-first[1])-edge[1]*(polygon[:,0]-first[0])
    if not inside:values=-values
    result=[]
    for p,q,a,b in zip(polygon,np.roll(polygon,-1,axis=0),values,np.roll(values,-1)):
        if a>=0:result.append(p)
        if (a<0<b) or (b<0<a):result.append(p+(q-p)*a/(a-b))
    return np.asarray(result,float).reshape(-1,2)


def subtract_convex(subject,known):
    """Disjoint convex outside pieces plus the remainder inside known."""
    subject=np.asarray(subject,float);known=np.asarray(known,float)
    q=known-known[0]
    signed=np.sum(q[:,0]*np.roll(q[:,1],-1)-q[:,1]*np.roll(q[:,0],-1))
    if signed<0:known=known[::-1]
    outside=[];remaining=subject
    for a,b in zip(known,np.roll(known,-1,axis=0)):
        if not len(remaining):break
        edge=b-a;values=edge[0]*(remaining[:,1]-a[1])-edge[1]*(remaining[:,0]-a[0])
        if (values>=0).all():continue
        if (values<=0).all():
            if polygon_area(remaining)>0:outside.append(remaining)
            return outside
        part=clip_halfplane(remaining,a,b,False)
        if polygon_area(part)>0:outside.append(part)
        remaining=clip_halfplane(remaining,a,b,True)
    return outside


def box_polygon(center,size,pose,margin=0.):
    c,s=np.cos(pose[2]),np.sin(pose[2]);rotation=np.array([[c,-s],[s,c]])
    return (np.asarray(center)[:2]+np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*(np.asarray(size)[:2]/2+margin))@rotation.T+np.asarray(pose)[:2]


def unknown_prisms(checker,pose,world_prisms=None):
    g=checker.grid;anchor=checker.anchor
    low,high=g.config['development']['stage2_navigation']['start_prior_z_bounds_m']
    if certificate(g.config) is not None:low,high=.02,1.15
    circle=None
    if anchor is not None:
        angle=np.arange(64)*2*np.pi/64
        circle=np.asarray(anchor)[:2]+np.column_stack((np.cos(angle),np.sin(angle)))*np.nextafter(.5,0.)
    physical=g.config['robot']['collision_boxes_base']
    definitions=(world_prisms if world_prisms is not None else
        [(box.name,*checker.body.z_bounds(box),box_polygon(box.center,box.size,pose,checker.body.margin))
         for box in checker.body.boxes])
    for name,z0,z1,original in definitions:
        # Keep the outward body endpoints. An internal boundary differing by
        # one ULP belongs to that same endpoint, rather than a new degenerate
        # slab; the remaining prism still covers the complete outward range.
        breaks=sorted(set([z0,z1]+[z for b in physical for z in [b['center'][2]-b['size'][2]/2,b['center'][2]+b['size'][2]/2] if z0+1e-12<z<z1-1e-12]+[z for z in [low,high] if z0+1e-12<z<z1-1e-12]))
        for a,b in zip(breaks,breaks[1:]):
            if b<=a:continue
            pieces=[original]
            if (circle is not None and a>=low-1e-12 and b<=high+1e-12 and
                    (np.linalg.norm(original-np.asarray(anchor)[:2],axis=1)<=.5-1e-12).all()):continue
            for own in physical:
                own_low=own['center'][2]-own['size'][2]/2;own_high=own['center'][2]+own['size'][2]/2
                if a>=own_low-1e-12 and b<=own_high+1e-12:
                    polygon=box_polygon(own['center'],own['size'],g.current_pose)
                    pieces=[p for piece in pieces for p in subtract_convex(piece,polygon)]
            if circle is not None and a>=low-1e-12 and b<=high+1e-12:
                pieces=[p for piece in pieces for p in subtract_convex(piece,circle)]
            for polygon in pieces:
                vertices=np.array([[*p,z] for p in polygon for z in [a,b]])
                if contains(g.config,vertices,anchor):continue
                yield name,vertices


def bisect_prism(vertices,minimum_span=.0125):
    """Two closed prisms whose union is exactly the original convex prism."""
    vertices=np.asarray(vertices,float);span=np.ptp(vertices,axis=0)
    axis=int(np.argmax(span))
    if span[axis]<=minimum_span:return None
    midpoint=(vertices[:,axis].min()+vertices[:,axis].max())/2
    low,high=vertices[:,2].min(),vertices[:,2].max();polygon=vertices[::2,:2]
    if axis==2:
        return tuple(np.array([[*p,z] for p in polygon for z in bounds])
                     for bounds in [(low,midpoint),(midpoint,high)])
    first=np.zeros(2);first[axis]=midpoint
    direction=np.zeros(2);direction[1-axis]=1.
    pieces=[clip_halfplane(polygon,first,first+direction,inside) for inside in [True,False]]
    if any(len(p)<3 or polygon_area(p)<=0 for p in pieces):return None
    return tuple(np.array([[*p,z] for p in pxy for z in [low,high]]) for pxy in pieces)


def prove_partition(proofs,grid,vertices,stamp,budget,deadline,depth=0):
    """Every positive leaf retains its own eligible original depth witnesses."""
    if perf_counter()>deadline:return dict(valid=False,pending=True)
    proof=proofs.certify(grid,vertices,stamp,budget)
    if proof['valid']:return proof
    if perf_counter()>deadline:return dict(valid=False,pending=True)
    children=bisect_prism(vertices) if depth<12 else None
    if children is None:return proof
    leaves=[]
    for child in children:
        result=prove_partition(proofs,grid,child,stamp,budget,deadline,depth+1)
        if not result['valid']:return dict(result,unproved_vertices_m=result.get('unproved_vertices_m',child.tolist()))
        leaves.append(dict(vertices_m=child.tolist(),proof=result))
    return dict(valid=True,qualification='complete_source_backed_partition',
                children=leaves,volume_only=True,free_voxel_written=False)


class DirectVolumeCover:
    def __init__(self,checker):
        self.checker=checker
        self.proofs=checker.required.proofs
        self.queries=0;self.accepted=0

    def assess(self,pose,stamp=None,budget=None,world_prisms=None):
        began=perf_counter();x=self.checker;g=x.grid
        stamp=g.time if stamp is None else float(stamp);budget=g.pose_budget if budget is None else float(budget)
        if not np.isfinite([stamp,budget]).all() or stamp<g.time or budget<g.pose_budget-1e-12:
            raise ValueError('Current or future cover evidence horizon required')
        self.queries+=1;records=[];wall=x.v2.get('direct_cover_budget_s',.15);tile_memo={}
        for layer,vertices in unknown_prisms(x,pose,world_prisms):
            pending=perf_counter()-began>wall
            if x.v2.get('fixed_spatial_tile_cover',{}).get('enabled',False):
                from .tile_cover import prove_tiled
                settings=x.v2['fixed_spatial_tile_cover']
                proof=prove_tiled(self.proofs,g,vertices,stamp,budget,began+wall,
                    settings['xy_pitch_m'],settings['z_step_m'],tile_memo)
                pending=bool(proof.get('pending',False))
            elif x.v2.get('adaptive_multiview_volume_cover',False):
                proof=prove_partition(self.proofs,g,vertices,stamp,budget,began+wall)
                pending=bool(proof.get('pending',False))
            else:proof=({'valid':False,'pending':True} if pending else self.proofs.certify(g,vertices,stamp,budget))
            if proof['valid'] and getattr(g,'ray_free',None) is not None:
                before=g.ray_free.revision
                g.ray_free.publish(g,vertices,proof)
                if g.ray_free.revision!=before:g.evidence_revision+=1
            record=dict(state='CERTIFIED_FREE' if proof['valid'] else 'PENDING' if pending else 'UNOBSERVED',
                layer=layer,required_vertices_m=vertices.tolist(),required_z_m=[float(vertices[:,2].min()),float(vertices[:,2].max())],
                free_proof=proof,source_time_s=g.time,geometry_epoch=g.geometry_epoch,
                map_revision=g.revision,evidence_revision=getattr(g,'evidence_revision',0))
            records.append(record)
            if not proof['valid']:
                return dict(valid=False,reason='v2_direct_cover_pending' if pending else 'v2_direct_cover_missing_depth',
                    v2_state='BUDGET_EXHAUSTED' if pending else 'UNKNOWN',
                    missing_xyz=np.empty((0,3)) if pending else np.array([vertices.mean(0)]),occupied_xyz=np.empty((0,3)),
                    assessment_complete=False,assessment_mode='first_unproved_direct_cover_piece',
                    unchecked_parts_not_classified=True,first_blocker=record,required_volume_audit=records,
                    map_revision=g.revision,evidence_revision=getattr(g,'evidence_revision',0),query_pose_se2=np.asarray(pose).tolist(),
                    query_wall_s=perf_counter()-began)
        self.accepted+=1
        return dict(valid=True,reason='v2_complete_direct_body_cover',v2_state=State.FREE.value,
            missing_xyz=np.empty((0,3)),occupied_xyz=np.empty((0,3)),assessment_complete=True,
            assessment_mode='complete_direct_body_cover',required_volume_audit=records,
            map_revision=g.revision,evidence_revision=getattr(g,'evidence_revision',0),query_pose_se2=np.asarray(pose).tolist(),
            query_wall_s=perf_counter()-began,prior_written_to_map=False)
