"""SAM directions rank observation poses; they never invent range or free cells."""
import math
import numpy as np
from rgbdnav.contracts import base_from_optical
from rgbdnav.planning import wrap


class BearingGuidance:
    def __init__(self,config,adapter,settings):
        self.settings=settings;self.perception=config['perception']
        self.rotation=(base_from_optical(config['camera'])@np.linalg.inv(adapter.rgb_from_depth))[:3,:3]
        self.intrinsics=np.asarray(adapter.kr)
        self.views=[];self.last_sequence=-1
        self.current_origin_prefix=bool(config['development']['stage2_navigation'].get('operable',{}).get('bearing_current_origin_prefix',False))

    def observe(self,source,detections):
        if source.frame.sequence<=self.last_sequence:return False
        options=[]
        for detection in detections:
            mask=np.asarray(detection['mask'],bool);score=float(detection['score'])
            if (mask.shape!=source.frame.rgb.shape[:2] or not math.isfinite(score) or
                score<self.perception['threshold'] or mask.sum()<self.perception['min_mask_pixels']):continue
            y,x=np.nonzero(mask)
            ray=self.rotation@np.linalg.solve(self.intrinsics,[x.mean()+.5,y.mean()+.5,1.])
            if ray[0]<=0:continue
            options.append((score,math.atan2(ray[1],ray[0])))
        self.last_sequence=source.frame.sequence
        if not options:return False
        score,relative=max(options)
        self.views.append(dict(sequence=source.frame.sequence,time_s=source.frame.time_s,
            anchor=source.anchor,pose=np.asarray(source.odom_pose).copy(),relative_yaw=relative,
            score=score,category=source.category,epoch=source.task_epoch))
        self.views=self.views[-32:]
        return True

    def recent(self,stamp,category,epoch,slam):
        result=[]
        for view in self.views:
            if view['category']!=category or view['epoch']!=epoch or not 0<=stamp-view['time_s']<=self.settings['bearing_memory_s']:continue
            pose=slam.source_pose(view['anchor'],view['pose'])
            result.append(dict(**view,current_pose=pose,yaw=wrap(pose[2]+view['relative_yaw'])))
        return result

    def rank(self,candidates,pose,stamp,category,epoch,slam):
        views=self.recent(stamp,category,epoch,slam)
        if len(views)<self.settings['bearing_minimum_observations']:return []
        latest=views[-1];direction=np.array([math.cos(latest['yaw']),math.sin(latest['yaw'])])
        source=latest['current_pose'][:2];current=np.asarray(pose)[:2]
        # Fixed short observation prefixes, not an assumed target distance.
        direct=[current+direction*d for d in (.6,.45,.3,.18)]
        results=[]
        for point in list(candidates)+direct:
            point=np.asarray(point,float)[:2];travel=float(np.linalg.norm(point-current))
            if not .15<=travel<=self.settings['bearing_prefix_m']+1e-8:continue
            delta=point-source;along=float(delta@direction)
            progress=float((point-current)@direction)
            if progress<.12 or along<=0:continue
            # The old source anchors the measured cone, not the robot's next
            # travel budget. Each newly planned prefix is bounded at CURRENT.
            # Keep the source timestamp, identity and multi-view cone checks.
            if not self.current_origin_prefix and np.linalg.norm(point-source)>self.settings['bearing_prefix_m']+.05:continue
            angle=math.atan2(delta[1],delta[0]);error=abs(wrap(angle-latest['yaw']))
            if error>self.settings['bearing_cone_rad']:continue
            support=0
            for view in views:
                v=point-view['current_pose'][:2]
                if np.linalg.norm(v)>.05 and abs(wrap(math.atan2(v[1],v[0])-view['yaw']))<=self.settings['bearing_cone_rad']:support+=1
            if support<self.settings['bearing_minimum_observations']:continue
            results.append((progress-.3*error-.1*travel,point.copy(),latest['sequence']))
        return sorted(results,key=lambda item:item[0],reverse=True)

    def diagnostics(self,stamp,category,epoch,slam):
        views=self.recent(stamp,category,epoch,slam)
        return dict(source_sequences=[v['sequence'] for v in views],
            source_times_s=[v['time_s'] for v in views],
            measured_yaws=[v['yaw'] for v in views],range_estimated=False,
            metric_target_confirmed=False,free_space_authority=False,
            prefix_origin='current_robot_pose' if self.current_origin_prefix else 'latest_observation_pose')
