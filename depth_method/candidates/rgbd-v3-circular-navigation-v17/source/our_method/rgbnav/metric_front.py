"""Translated RGB views measure target-height facades, with causal evidence."""
from collections import deque
import hashlib
import json
import math
import cv2
import numpy as np
from .geometry import camera_intrinsics
from .laser_front import laser_pose_quality
from .stereo_geometry import triangulate_matches,fit_vertical_front
from .world_extent_center import world_extent_center


SOURCE='metric_RGB_multiview_facade'


def unit(value):
    value=np.asarray(value,float)
    return value/max(float(np.linalg.norm(value)),1e-9)


def camera_independent(a,b,distance=.10,angle=None):
    if np.linalg.norm(a[:2,3]-b[:2,3])>=distance:return True
    if angle is None:return False
    ya=math.atan2(a[1,2],a[0,2]);yb=math.atan2(b[1,2],b[0,2])
    return abs(math.atan2(math.sin(ya-yb),math.cos(ya-yb)))>=angle


class MetricFrontMemory:
    def __init__(self,config):
        self.config=config;self.settings=config['metric_front'];self.K=camera_intrinsics(config['camera'])
        self.proposals={};self.visuals=deque(maxlen=60);self.selected=[];self.center_views=[]
        self.front=None;self.stats=dict(plane_ready=False,center_ready=False);self.certificates={}
        self.latest_time=-1.

    def add_visual(self,mask,camera,stamp,kind):
        if self.visuals and stamp<=self.visuals[-1]['time_s']:return
        if kind=='causal_visual_prompt_track':return
        vv,uu=np.nonzero(mask)
        if len(uu)<self.config['perception']['min_mask_pixels']:return
        self.visuals.append(dict(mask=mask.copy(),camera=camera.copy(),time_s=float(stamp),kind=kind,
            complete=bool(uu.min()>3 and uu.max()<mask.shape[1]-4),
            uv=np.array([(float(uu.min())+float(uu.max()))*.5,float(vv.mean())])))

    def add_proposal(self,evidence):
        p=evidence['plane'];s=self.settings;quality=evidence['quality']
        if (p['points']<s['min_plane_points'] or p['width_m']<s['min_plane_width_m']
                or p['height_m']<s['min_plane_height_m'] or p['plane_rmse_m']>s['max_plane_rmse_m']
                or quality['median_reprojection_px'] is None
                or quality['median_reprojection_px']>s['max_reprojection_px']):return
        stamp=evidence['source_time_s'];old=self.proposals.get(stamp)
        score=p['points']*min(evidence['baseline_m'],.3)/(quality['median_reprojection_px']+.2)
        evidence=dict(evidence,score=float(score))
        if old is None or score>old['score']:self.proposals[stamp]=evidence

    def consensus(self,time_s):
        s=self.settings
        self.latest_time=max(self.latest_time,time_s)
        self.proposals={t:e for t,e in self.proposals.items()
            if self.latest_time-e['measurement_time_s']<=s['memory_s']}
        values=[e for e in self.proposals.values() if 0.<=time_s-e['measurement_time_s']<=s['memory_s']]
        self.selected=[]
        if len(values)<s['independent_sources']:return None
        reference=np.median([e['seed']['center_xy'] for e in values],axis=0)
        best=[];best_score=-1.
        for center in values:
            n=unit(center['plane']['normal_xy'])
            distance=float(center['plane']['offset_m']-n@reference)
            cluster=[]
            for e in sorted(values,key=lambda e:-e['score']):
                m=unit(e['plane']['normal_xy']);dot=float(m@n)
                if dot<math.cos(s['consensus_angle_rad']):continue
                residual=float((e['plane']['offset_m']-m@reference)/dot)
                if abs(residual-distance)>s['consensus_range_m']:continue
                if any(not camera_independent(e['source_camera'],old['source_camera'],s['source_translation_m'])
                        for old in cluster):continue
                cluster.append(e)
                if len(cluster)>=s.get('max_consensus_sources',5):break
            score=sum(e['score'] for e in cluster)
            if len(cluster)>=s['independent_sources'] and score>best_score:best,best_score=cluster,score
        if not best:return None
        reference=np.median([e['seed']['center_xy'] for e in best],axis=0)
        weights=np.array([e['score'] for e in best]);weights=np.minimum(weights,2*np.median(weights))
        normal=unit(np.sum(np.array([e['plane']['normal_xy'] for e in best])*weights[:,None],axis=0))
        offsets=np.array([(e['plane']['offset_m']-np.asarray(e['plane']['normal_xy'])@reference)
            /max(float(np.asarray(e['plane']['normal_xy'])@normal),1e-8) for e in best])
        offset=float(normal@reference+np.median(offsets));self.selected=best
        return normal,offset,reference

    def estimate(self,time_s,*,visual_stamp,confirmed,pose_good):
        model=self.consensus(time_s);self.center_views=[]
        if model is None:
            self.front=None;self.stats=dict(plane_ready=False,center_ready=False,proposed_sources=len(self.proposals))
            return None
        normal,offset,reference=model;tangent=np.array([-normal[1],normal[0]])
        candidates=[];provisional=[]
        for view in self.visuals:
            if not view['complete'] or not 0.<=time_s-view['time_s']<=self.settings['memory_s']:continue
            camera=view['camera']
            if self.settings.get('center_estimator')=='projected_world_extent':
                key=(tuple(normal),float(offset))
                if view.get('extent_model_key')!=key:
                    view['extent_measurement']=world_extent_center(view['mask'],camera,self.K,normal,offset)
                    view['extent_model_key']=key
                measurement=view['extent_measurement']
                if measurement is None:continue
                center=measurement['center_xy']
            else:
                u,v=view['uv']
                ray=camera[:3,:3]@np.array([(u-self.K[0,2])/self.K[0,0],(v-self.K[1,2])/self.K[1,1],1.])
                denominator=float(normal@ray[:2])
                if abs(denominator)<.2:continue
                distance=float((offset-normal@camera[:2,3])/denominator)
                if distance<=0.:continue
                center=camera[:2,3]+distance*ray[:2]
            if np.linalg.norm(center-reference)>.8:continue
            provisional.append((view,center))
            incidence=float(normal@(camera[:2,3]-center)/max(np.linalg.norm(camera[:2,3]-center),1e-8))
            if incidence>=self.settings['center_min_incidence']:candidates.append((view,center))
        # Frontal full extents replace oblique mask mass. Independent geometry
        # sources establish range; two distinct sufficiently changed images
        # confirm the lateral middle without pretending a stopped camera has
        # acquired a new stereo measurement.
        chosen=[]
        for view,center in reversed(candidates):
            if any(not camera_independent(view['camera'],old[0]['camera'],.035,.06) for old in chosen):continue
            if chosen and abs(float(tangent@(center-chosen[0][1])))>self.settings['center_consistency_m']:continue
            chosen.append((view,center))
            if len(chosen)>=3:break
        center_ready=len(chosen)>=2
        if chosen:center=np.median([item[1] for item in chosen],axis=0)
        elif provisional:center=provisional[-1][1]
        else:center=reference+(offset-normal@reference)*normal
        center=center+(offset-normal@center)*normal
        self.center_views=[item[0] for item in chosen]
        ready=bool(center_ready and confirmed and pose_good and 0.<=time_s-visual_stamp<.6)
        self.front=dict(center_xy=np.asarray(center),normal_xy=normal,heading_rad=math.atan2(-normal[1],-normal[0]),
            source=SOURCE,plane_ready=True,geometry_ready=bool(center_ready),ready=ready,
            center_complete=bool(center_ready),center_source=(
                'full_SAM_world_tangent_extent_middle_on_metric_facade'
                if self.settings.get('center_estimator')=='projected_world_extent'
                else 'full_frontal_SAM_extent_on_metric_multiview_facade'),
            last_seen_s=float(visual_stamp),observation_times_s=sorted({e['measurement_time_s'] for e in self.selected}),
            metric_measurement_time_s=max(e['measurement_time_s'] for e in self.selected),
            metric_source_times_s=sorted(e['source_time_s'] for e in self.selected),
            metric_plane_offset_m=offset,metric_geometry_sources=len(self.selected),
            metric_center_source_times_s=sorted(v['time_s'] for v in self.center_views),
            plane_rmse_m=float(max(e['plane']['plane_rmse_m'] for e in self.selected)))
        identity=[[(e['source_time_s'],e['measurement_time_s']) for e in self.selected],
            self.front['metric_center_source_times_s'],normal.tolist(),center.tolist()]
        self.front['metric_certificate_id']=hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:20]
        self.stats=dict(plane_ready=True,center_ready=bool(center_ready),proposed_sources=len(self.proposals),
            independent_sources=len(self.selected),center_views=len(self.center_views),
            center_estimator=self.settings.get('center_estimator','pixel_bbox_ray'),
            last_measurement_time_s=self.front['metric_measurement_time_s'],current_pose_good=bool(pose_good))
        return self.front.copy()

    def capture_certificate(self,front):
        identity=front.get('metric_certificate_id')
        if identity in self.certificates:return True
        if self.front is None or identity!=self.front['metric_certificate_id']:return False
        arrays={k:v.copy() for k,v in self.snapshot().items()}
        arrays['metric_front_certificate_id']=np.array(identity)
        self.certificates[identity]=arrays
        return True

    def certificate_snapshot(self,identity):
        return {k:v.copy() for k,v in self.certificates.get(identity,{}).items()}

    def snapshot(self):
        arrays={}
        for i,e in enumerate(self.selected):
            prefix=f'metric_front_evidence_{i}_'
            for name in ('source_uv','measurement_uv','source_camera','measurement_camera','source_mask'):
                arrays[prefix+name]=np.asarray(e[name]).copy()
            arrays[prefix+'source_time_s']=np.array(e['source_time_s'])
            arrays[prefix+'measurement_time_s']=np.array(e['measurement_time_s'])
            arrays[prefix+'seed_center_xy']=np.asarray(e['seed']['center_xy'])
            arrays[prefix+'seed_normal_xy']=np.asarray(e['seed']['normal_xy'])
        arrays['metric_front_evidence_count']=np.array(len(self.selected),np.int32)
        for i,view in enumerate(self.center_views):
            prefix=f'metric_front_center_{i}_'
            arrays[prefix+'mask']=view['mask'];arrays[prefix+'camera']=view['camera']
            arrays[prefix+'time_s']=np.array(view['time_s'])
        arrays['metric_front_center_count']=np.array(len(self.center_views),np.int32)
        arrays['metric_front_center_estimator']=np.array(self.settings.get('center_estimator','pixel_bbox_ray'))
        return arrays


class MetricFrontTracker:
    def __init__(self,config):
        self.config=config;self.settings=config['metric_front'];self.K=camera_intrinsics(config['camera'])
        cv2.setNumThreads(self.settings.get('cv_threads',2))
        self.reset()

    def reset(self):
        self.frames=deque();self.keyframes=[];self.last_seed_camera=None;self.last_seed_time=-1e6
        self.last_visual_time=-1e6;self.last_time=-1.;self.stats={}

    def _advance(self,keyframe,entries):
        for frame in entries:
            if frame['time_s']<=keyframe['last_time']:continue
            current=keyframe['current_uv'].reshape(-1,1,2).astype(np.float32)
            if len(current)<12:return False
            nxt,ok,error=cv2.calcOpticalFlowPyrLK(keyframe['gray'],frame['gray'],current,None,winSize=(31,31),maxLevel=4)
            back,b_ok,_=cv2.calcOpticalFlowPyrLK(frame['gray'],keyframe['gray'],nxt,None,winSize=(31,31),maxLevel=4)
            nxt=nxt.reshape(-1,2);back=back.reshape(-1,2)
            good=ok.ravel().astype(bool)&b_ok.ravel().astype(bool)&(error.ravel()<25.)
            good&=(np.linalg.norm(back-current.reshape(-1,2),axis=1)<1.)&np.isfinite(nxt).all(1)
            good&=(nxt[:,0]>=0)&(nxt[:,0]<frame['gray'].shape[1])&(nxt[:,1]>=0)&(nxt[:,1]<frame['gray'].shape[0])
            keyframe['source_uv']=keyframe['source_uv'][good];keyframe['current_uv']=nxt[good]
            keyframe['gray']=frame['gray'];keyframe['last_time']=frame['time_s']
        return len(keyframe['current_uv'])>=12

    def step(self,observation,geometry,target):
        stamp=float(observation.time_s)
        if stamp<=self.last_time:raise ValueError('Metric tracker requires increasing observations')
        self.last_time=stamp
        target.metric_pose_good=laser_pose_quality(geometry,stamp,self.config['axis_docking'])
        if not geometry.tracked:
            self.frames.clear();self.keyframes=[];self.stats=dict(reason='untracked_observation');return
        frame=dict(time_s=stamp,gray=cv2.cvtColor(observation.rgb,cv2.COLOR_RGB2GRAY),
            camera=geometry.map_from_camera.copy(),pose_good=target.metric_pose_good)
        self.frames.append(frame)
        while self.frames and stamp-self.frames[0]['time_s']>self.settings['cache_s']:self.frames.popleft()
        visual_stamp=float(getattr(target,'visual_last_seen',-1e6));source=next((f for f in self.frames if f['time_s']==visual_stamp),None)
        if source is not None and visual_stamp>self.last_visual_time and target.confirmed(stamp):
            self.last_visual_time=visual_stamp
            target.metric_memory.add_visual(target.visual_mask,source['camera'],visual_stamp,target.visual_match_kind)
            seed=target.monocular_front_pose(visual_stamp,provisional=True)
            independent=(self.last_seed_camera is None or camera_independent(source['camera'],self.last_seed_camera,self.settings['source_translation_m']))
            if (seed is not None and target.visual_match_kind!='causal_visual_prompt_track'
                    and source['pose_good'] and independent
                    and visual_stamp-self.last_seed_time>=self.settings['seed_interval_s']):
                vv,uu=np.nonzero(target.visual_mask)
                if len(uu):
                    width=int(np.ptp(uu));roi=np.zeros(source['gray'].shape,np.uint8)
                    roi[int(vv.min()+np.ptp(vv)*.45):,max(0,int(uu.min())-width//5):min(roi.shape[1],int(uu.max())+width//5+1)]=255
                    features=cv2.goodFeaturesToTrack(source['gray'],self.settings['max_features'],.003,3,mask=roi,blockSize=5)
                    if features is not None:
                        self.keyframes.append(dict(source_time_s=visual_stamp,last_time=visual_stamp,
                            source_camera=source['camera'].copy(),source_mask=target.visual_mask.copy(),
                            source_uv=features.reshape(-1,2).copy(),current_uv=features.reshape(-1,2).copy(),
                            gray=source['gray'],seed={k:np.asarray(v).copy() if k in ('center_xy','normal_xy') else v for k,v in seed.items()},
                            last_measurement_time=-1e6))
                        self.last_seed_time=visual_stamp;self.last_seed_camera=source['camera'].copy()
        active=[];proposals=0
        for keyframe in self.keyframes[-self.settings['max_keyframes']:]:
            if not self._advance(keyframe,self.frames):continue
            baseline=float(np.linalg.norm(frame['camera'][:3,3]-keyframe['source_camera'][:3,3]))
            if baseline>self.settings['max_baseline_m'] or stamp-keyframe['source_time_s']>5.:continue
            active.append(keyframe)
            if (not frame['pose_good'] or baseline<self.settings['min_baseline_m']
                    or stamp-keyframe['last_measurement_time']<self.settings['fit_period_s']-1e-8):continue
            keyframe['last_measurement_time']=stamp
            points,quality=triangulate_matches(keyframe['source_uv'],keyframe['current_uv'],keyframe['source_camera'],frame['camera'],self.K)
            front=fit_vertical_front(points,keyframe['seed'],height_max=self.settings['height_max_m'])
            if front is None:continue
            evidence=dict(source_time_s=keyframe['source_time_s'],measurement_time_s=stamp,
                source_camera=keyframe['source_camera'].copy(),measurement_camera=frame['camera'].copy(),
                source_mask=keyframe['source_mask'].copy(),source_uv=keyframe['source_uv'].copy(),
                measurement_uv=keyframe['current_uv'].copy(),seed=keyframe['seed'],plane=front,quality=quality,baseline_m=baseline)
            target.metric_memory.add_proposal(evidence);proposals+=1
        self.keyframes=active
        target.metric_memory.estimate(stamp,visual_stamp=visual_stamp,confirmed=target.confirmed(stamp),pose_good=target.metric_pose_good)
        self.stats=dict(active_keyframes=len(active),buffered_frames=len(self.frames),proposals_this_frame=proposals,
            **target.metric_memory.stats)
