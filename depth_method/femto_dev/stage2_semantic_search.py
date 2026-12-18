"""Measured support-instance hints for object discovery, never target fixes."""
import numpy as np
from rgbdnav.contracts import transform,pose_matrix,base_from_optical
from .stage2_slam import compose,inverse,move_points


class SemanticSearchMemory:
    def __init__(self,config):
        self.config=config;self.settings=config['development']['stage2_navigation'].get('semantic_search',{})
        self.instances=[];self.last_sequence=-1

    def current_center(self,hint,slam):
        source=np.asarray(hint['source_pose'])
        correction=compose(slam.source_pose(hint['anchor_id'],source),inverse(source))
        return move_points(np.asarray(hint['center'])[None,:],correction)[0]

    def observe(self,frame,pose,surfaces,adapter,slam):
        if frame.sequence<=self.last_sequence:return
        self.last_sequence=frame.sequence
        _,cloud,_,_,_,uv,inside=adapter.project(frame)
        ids=np.flatnonzero(inside);pixels=np.rint(uv[inside]).astype(int)
        world=transform(cloud,pose_matrix(pose)@base_from_optical(self.config['camera']))
        for surface in surfaces:
            mask=np.asarray(surface['mask'],bool)
            if mask.shape!=frame.rgb.shape[:2] or surface['score']<self.config['perception']['threshold']:continue
            selected=ids[mask[pixels[:,1],pixels[:,0]]]
            points=world[selected];points=points[(points[:,2]>=.4)&(points[:,2]<=1.15)]
            if len(points)<30:continue
            center=np.median(points,axis=0)
            candidates=[h for h in self.instances if np.linalg.norm(self.current_center(h,slam)[:2]-center[:2])<.5]
            if candidates:hint=min(candidates,key=lambda h:np.linalg.norm(self.current_center(h,slam)[:2]-center[:2]))
            else:
                hint=dict(id=max((h['id'] for h in self.instances),default=-1)+1,inspections=0)
                self.instances.append(hint)
            hint.update(center=center.tolist(),source_pose=np.asarray(pose).tolist(),anchor_id=slam.anchor_id,
                sequence=int(frame.sequence),time_s=frame.time_s,score=float(surface['score']),
                cropped_left=bool(mask[:,0].any()),cropped_right=bool(mask[:,-1].any()),
                measured_depth_points=len(points),target_confirmed=False,free_space_authority=False)
        self.instances=self.instances[-32:]

    def candidates(self,stamp,pose,slam):
        options=[]
        for hint in self.instances:
            attempts=hint['inspections']+hint.get('failed_approaches',0)
            if stamp-hint['time_s']>self.settings.get('memory_s',30.) or attempts>=self.settings.get('inspections_per_instance',2):continue
            center=self.current_center(hint,slam)
            distance=np.linalg.norm(center[:2]-pose[:2])
            score=hint['score']-.1*distance-.5*attempts
            options.append((score,hint,center))
        return sorted(options,key=lambda item:item[0],reverse=True)

    def choose(self,stamp,pose,slam):
        options=self.candidates(stamp,pose,slam)
        return options[0][1:] if options else None

    def inspected(self,identifier):
        for hint in self.instances:
            if hint['id']==identifier:hint['inspections']+=1

    def failed_approach(self,identifier,stamp,reason):
        for hint in self.instances:
            if hint['id']==identifier:
                hint['failed_approaches']=hint.get('failed_approaches',0)+1
                hint['last_approach_failure']=dict(time_s=stamp,reason=reason)

    def diagnostics(self):
        return dict(instances=self.instances,last_sequence=self.last_sequence,
            support_hints_are_not_object_detections=True,motion_authority=False)
