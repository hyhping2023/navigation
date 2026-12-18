"""Keep semantic provenance; fresh depth corroborates the known work area."""
import numpy as np


class CompletedViewBridge:
    def __init__(self,settings,limits,pose,stamp,image_shape,source,stopped,observe_since_s=None):
        age=stamp-source['time_s']
        point=np.asarray(source['source_point_base'],float)
        self.observed_since=float(source['time_s'] if observe_since_s is None else observe_since_s)
        if (not stopped or not source.get('horizontal_complete') or
                not 0<=age<=limits['identity_source_age_s'] or
                source['time_s']<self.observed_since or
                source.get('depth_points',0)<limits['minimum_depth_points'] or
                point.shape!=(3,) or not np.isfinite(point).all()):
            raise ValueError('A fresh complete stopped RGB-D target is required')
        self.origin=np.asarray(pose,float).copy()
        if self.origin.shape!=(3,) or not np.isfinite(self.origin).all():
            raise ValueError('Invalid measured pose')
        self.sequence=int(source['sequence']);self.source_time=float(source['time_s'])
        self.point=point.copy();self.category=source['category'];self.captured_s=float(stamp)
        self.max_s=settings['completed_view_bridge_max_s']
        self.max_translation=settings['completed_view_bridge_max_translation_m']
        self.interval=settings['completed_view_bridge_support_interval_s']
        self.required=settings['completed_view_bridge_min_sources']
        self.height,self.width=image_shape[:2]
        self.support=[];self.reason='complete_stopped_view_captured';self.ready=False
        self.age=age;self.translation=0.

    def in_scope(self,stamp,pose,source):
        self.age=float(stamp-self.source_time)
        self.translation=float(np.linalg.norm(np.asarray(pose)[:2]-self.origin[:2]))
        same=bool(source and source.get('sequence')==self.sequence and
            source.get('time_s')==self.source_time and source.get('category')==self.category and
            source.get('horizontal_complete') and
            np.array_equal(np.asarray(source.get('source_point_base')),self.point))
        valid=bool(same and 0<=self.age<=self.max_s and self.translation<=self.max_translation+1e-9)
        if not valid:self.reason='complete_view_scope_expired_or_reference_changed';self.support=[];self.ready=False
        return valid

    def observe(self,frame,pose,source,live,gap,stopped,edge_ready):
        if not self.in_scope(frame.time_s,pose,source):return False
        pixel=live.get('pixel',[])
        visible=bool(len(pixel)==2 and np.isfinite(pixel).all() and
            0<=pixel[0]<self.width and 0<=pixel[1]<self.height and
            live.get('source_sequence')==self.sequence and live.get('source_time_s')==self.source_time)
        fresh=bool(gap.get('valid') and gap.get('associated_with_target') and
            gap.get('source_time_s')==frame.time_s and tuple(frame.rgb.shape[:2])==(self.height,self.width))
        if not(stopped and edge_ready and visible and fresh):
            self.support=[];self.ready=False;self.reason='current_depth_or_stopped_pose_not_corroborated';return False
        item=dict(sequence=int(frame.sequence),time_s=float(frame.time_s),
            target_support_distance_m=gap['target_support_distance_m'],points=gap['points'],
            front_gap_m=gap['front_gap_m'])
        if not self.support:self.support=[item]
        elif frame.sequence>self.support[-1]['sequence'] and frame.time_s-self.support[0]['time_s']>=self.interval-1e-8:
            self.support.append(item)
        self.ready=len(self.support)>=self.required
        self.reason='current_depth_corroborated_known_complete_view' if self.ready else 'waiting_for_independent_current_depth'
        return self.ready

    def diagnostics(self):
        return dict(ready=bool(self.ready),reason=self.reason,source_sequence=self.sequence,
            source_time_s=self.source_time,captured_s=self.captured_s,
            complete_view_observe_since_s=self.observed_since,
            source_age_s=self.age,translation_m=self.translation,maximum_s=self.max_s,
            maximum_translation_m=self.max_translation,current_depth_sources=self.support.copy(),
            source_time_restamped=False,free_space_authority=False)
