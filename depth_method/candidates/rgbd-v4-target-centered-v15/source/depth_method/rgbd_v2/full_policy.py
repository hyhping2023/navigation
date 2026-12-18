"""Complete three-stage v2 integration with original-source async semantics."""
import numpy as np
from .policy import DepthV2Policy
from .semantic_async import AsyncSemantics,SemanticSource


class DepthV2SystemPolicy(DepthV2Policy):
    def __init__(self,config,category,detector=None,peek_side=0):
        super().__init__(config,category,None,peek_side)
        self.system=config['development']['stage2_navigation']['depth_v2']['system']
        self.async_semantics=None if detector is None else AsyncSemantics(detector)
        self.semantic_diagnostics=[];self.last_async_submission=-np.inf

    def update_semantics(self,frame,pose):
        backend=self.async_semantics
        if backend is None:return
        for result in backend.poll():
            source=result['source'];age=frame.time_s-source.frame.time_s
            record=dict(source_sequence=source.frame.sequence,source_time_s=source.frame.time_s,
                        accepted=False,age_s=age,error=result.get('error'))
            if (result.get('error') is None and source.task_epoch==self.epoch and source.category==self.category and
                    0<=age<=self.system['semantic_max_source_age_s']):
                corrected=np.asarray(self.odometry.source_pose(source.anchor,source.odom_pose))
                self.target.identity_landmarks=(source.frame.sequence,source.frame.time_s,
                    result.get('identity_landmarks',[]))
                if self.settings.get('semantic_experiment',{}).get('sink_parts',{}).get('retain_known_faucet',False):
                    self.target.current_support.now=frame.time_s
                    self.target.current_support.budget=self.grid.pose_budget
                self.target_bearings.observe(source.frame,corrected,result['detections'])
                self.target.update_native(source.frame,corrected,result['detections'])
                if self.settings.get('semantic_search',{}).get('enabled',False) and self.category=='board':
                    self.semantic_search_memory.observe(source.frame,corrected,result['surfaces'],self.adapter,self.odometry)
                record.update(accepted=True,pose_reexpressed_in_current_geometry=True,
                              source_time_refreshed=False,geometry_epoch=self.grid.geometry_epoch)
            self.semantic_diagnostics.append(record)
        self.semantic_diagnostics=self.semantic_diagnostics[-32:]
        if frame.time_s-self.last_async_submission>=self.config['perception']['period_s']-1e-8:
            source=SemanticSource(frame,self.odometry.anchor_id,tuple(np.asarray(pose,float)),self.category,self.epoch)
            backend.submit(source);self.last_async_submission=frame.time_s

    def step_native(self,frame,applied_vw=(0.,0.)):
        packet=super().step_native(frame,applied_vw)
        packet['system_revision']=self.system['revision']
        packet['semantic_detector_enabled']=self.async_semantics is not None
        packet['async_semantics']=dict(accepted_sources=self.semantic_diagnostics,
            submitted=0 if self.async_semantics is None else self.async_semantics.submitted,
            completed=0 if self.async_semantics is None else self.async_semantics.completed,
            frame_age_limit_s=self.system['semantic_max_source_age_s'],masks_applied_to_current_image=False)
        return packet

    def shutdown(self):
        if self.async_semantics is not None:self.async_semantics.close()
