"""Associate a measured front edge with the target work area; no USD input."""
import math
import numpy as np
from rgbdnav.contracts import transform,base_from_optical
from rgbdnav.planning import wrap
from .target import world_points,base_points

def fit_front_edges(points,target,observer,settings,previous_normal=None):
    points=np.asarray(points,float);target=np.asarray(target,float);observer=np.asarray(observer,float)[:2]
    valid=np.isfinite(points).all(1)
    valid&=(points[:,2]>=max(.55,target[2]-.25))&(points[:,2]<=min(1.15,max(.95,target[2]+.06)))
    valid&=np.linalg.norm(points[:,:2]-target[:2],axis=1)<=settings['normal_target_radius_m']
    points=points[valid]
    if len(points)<40:return []
    # All endpoints still enter the obstacle map; this reduction is edge fitting only.
    _,ids=np.unique(np.floor(points/.015).astype(int),axis=0,return_index=True);points=points[ids]
    if len(points)>3000:points=points[np.linspace(0,len(points)-1,3000).astype(int)]
    xy=points[:,:2];rng=np.random.default_rng(19);models=[]
    for a,b in rng.integers(0,len(points),size=(120,2)):
        tangent=xy[b]-xy[a];length=np.linalg.norm(tangent)
        if length<.15:continue
        tangent/=length;normal=np.array([-tangent[1],tangent[0]])
        if normal@(observer-xy[a])<0:normal=-normal
        distances=(xy-xy[a])@normal;inliers=abs(distances)<settings['edge_max_residual_m']
        if inliers.sum()<18:continue
        support=points[inliers]
        _,_,axes=np.linalg.svd(support[:,:2]-support[:,:2].mean(0),full_matrices=False)
        tangent=axes[0];normal=np.array([-tangent[1],tangent[0]])
        if normal@(observer-support[:,:2].mean(0))<0:normal=-normal
        along=support[:,:2]@tangent
        lo,hi=np.quantile(along,[.03,.97]);span=hi-lo
        if span<settings['edge_min_span_m']:continue
        offset=float(np.median(support[:,:2]@normal))
        behind=float(target[:2]@normal-offset)
        if not -.65<=behind<=.10:continue
        # A front boundary has virtually no same-height surface in front of it.
        # This rejects arbitrary lines through the interior of a tabletop.
        zlo,zhi=np.quantile(support[:,2],[.1,.9]);vertical=zhi-zlo
        front_fraction=float(np.mean(distances>.035))
        if vertical<.035 and front_fraction>.08:continue
        if previous_normal is not None and normal@previous_normal<math.cos(settings['edge_direction_tolerance_rad']):continue
        projected=target[:2]+(offset-target[:2]@normal)*normal
        if not lo-.12<=projected@tangent<=hi+.12:continue
        residual=float(np.median(abs(support[:,:2]@normal-offset)))
        yaw=math.atan2(-normal[1],-normal[0])
        score=min(span,1.)+min(vertical,.2)*2+.002*min(len(support),300)-residual*10-abs(behind)*.25+.5*float(np.median(support[:,2]))
        models.append(dict(point=projected,normal=normal,tangent=tangent,yaw=yaw,
            span_m=float(span),residual_m=residual,points=len(support),vertical_span_m=float(vertical),
            height_m=float(np.median(support[:,2])),score=score,
            endpoints=np.array([normal*offset+tangent*lo,normal*offset+tangent*hi])))
    models.sort(key=lambda r:r['score'],reverse=True)
    unique=[]
    for m in models:
        if any(abs(wrap(m['yaw']-n['yaw']))<.08 and np.linalg.norm(m['point']-n['point'])<.08 for n in unique):continue
        unique.append(m)
        if len(unique)==4:break
    return unique

class EdgeReference:
    def __init__(self,config,adapter,slam):
        self.config=config;self.adapter=adapter;self.slam=slam
        self.p=config['development']['stage2_navigation']['operable'];self.record=None
        self.confirmations=0;self.last_sequence=-1;self.last=dict(valid=False,reason='not_observed')

    def current(self):
        if self.record is None:return None
        r=self.record;pose=self.slam.source_pose(r['anchor'],r['pose'])
        point=world_points(np.array([[*r['point'],0.]]),pose)[0,:2]
        angle=pose[2];c,s=np.cos(angle),np.sin(angle);normal=np.array([[c,-s],[s,c]])@r['normal']
        return dict(point=point,normal=normal,tangent=np.array([-normal[1],normal[0]]),
            yaw=wrap(angle+r['yaw']),span_m=r['span_m'],residual_m=r['residual_m'],
            time_s=r['time_s'],sequence=r['sequence'],height_m=r['height_m'],confirmations=self.confirmations)

    def models(self,frame,pose,target,previous_normal):
        _,cloud,*_=self.adapter.project(frame)
        points=transform(cloud,base_from_optical(self.config['camera']))
        region=base_points(np.asarray(target)[None,:],pose)[0]
        return fit_front_edges(points,region,[0,0],self.p,previous_normal)

    def update(self,frame,pose,target):
        if target is None or frame.sequence<=self.last_sequence:return self.current()
        self.last_sequence=frame.sequence
        if self.p.get('lock_first_edge_reference') and self.confirmations>=self.p['edge_confirmation_frames']:
            self.last=dict(valid=False,reason='first_trusted_map_edge_locked',source_time_s=frame.time_s,
                retained_reference_time_s=self.record['time_s'])
            return self.current()
        old=self.current();oldnormal=None
        if old is not None:
            c,s=np.cos(pose[2]),np.sin(pose[2]);oldnormal=np.array([[c,s],[-s,c]])@old['normal']
        models=self.models(frame,pose,target,oldnormal)
        if not models:
            self.last=dict(valid=False,reason='no_associated_front_edge',source_time_s=frame.time_s)
            return old
        chosen=models[0];world=world_points(np.array([[*chosen['point'],chosen['height_m']]]),pose)[0,:2]
        normal=np.array([[np.cos(pose[2]),-np.sin(pose[2])],[np.sin(pose[2]),np.cos(pose[2])]])@chosen['normal']
        if old is not None and (abs(wrap(chosen['yaw']+pose[2]-old['yaw']))>self.p['edge_direction_tolerance_rad'] or abs((world-old['point'])@old['normal'])>.08):
            self.last=dict(valid=False,reason='different_edge_preserves_reference',source_time_s=frame.time_s)
            return old
        if old is not None:
            difference=wrap(chosen['yaw']+pose[2]-old['yaw'])
            if abs(difference)>self.p.get('edge_update_step_rad',self.p['edge_direction_tolerance_rad']):
                self.last=dict(valid=False,reason='direction_outlier_preserves_same_edge',source_time_s=frame.time_s)
                return old
        self.confirmations+=1
        self.record=dict(chosen,anchor=self.slam.anchor_id,pose=np.asarray(pose).copy(),time_s=frame.time_s,sequence=frame.sequence)
        self.last=dict(valid=True,reason='same_workarea_front_edge',source_time_s=frame.time_s,
            points=chosen['points'],span_m=chosen['span_m'],residual_m=chosen['residual_m'])
        return self.current()

    def diagnostics(self,pose,stamp):
        e=self.current()
        if e is None:return dict(valid=False,measurement=self.last)
        return dict(valid=bool(0<=stamp-e['time_s']<=self.p['edge_age_s']),
            **{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in e.items()},
            yaw_error_rad=wrap(e['yaw']-pose[2]),measurement=self.last)
