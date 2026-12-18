"""Measured pivot readiness uses the observed stopping speed, not the speed cap."""
import numpy as np
from femto_dev.stage2_slam import KeyframeSLAM
from femto_dev.three_stage import fit_depth_se2_clouds
from rgbd_v2.depth_samples import sparse_surface_samples
from rgbdnav.odometry import Tracking
from rgbdnav.planning import wrap
from .motion_consistency import MotionEvidence, within


class MeasuredPivotSLAM(KeyframeSLAM):
    def __init__(self, config, adapter):
        super().__init__(config,adapter)
        self._last_moving_speed=None;self._pivot_settle=None
        self.depth_motion_diagnostic={'status':'not_used'}
        self._recovery_zero_since=None
        self._recovery_feedback_time=None
        self._recovery_reference_time=None
        self._recovery_attempts=0
        self._recovery_proposals=[]
        self.stopped_recovery_diagnostic={'status':'not_used'}
        self.motion_evidence=MotionEvidence(config['execution'])
        self.motion_recovery_pending=False
        self.motion_commit_diagnostic={'status':'not_used'}
        self.pose_recovery_revision=0
        self.pose_recovery_event=None

    def validate_native_motion(self,frame,fit,reason,dt):
        reference=self.native_reference[2]
        envelope=self.motion_evidence.envelope(reference,frame.time_s)
        after_rejection=self.loss_since is not None
        suspect=(envelope['available'] and not within(fit,envelope)) or after_rejection
        detail=dict(status='ordinary_measured_motion',reason=reason,envelope=envelope,
                    candidate_translation_m=float(np.linalg.norm(fit[1])),
                    reference_time_s=reference,after_rejection=after_rejection,
                    source_reference_committed=False)
        self.motion_commit_diagnostic=detail
        if not suspect:
            detail['source_reference_committed']=True
            return fit,reason
        # Densification is lazy: only an anomalous/reacquired proposal needs
        # independent bidirectional multi-density measured-depth corroboration.
        measured=fit if reason=='native_depth_full_se2_rank_checked' else self.depth_motion_fit(frame.depth_m)
        if measured is not None and within(measured,envelope):
            detail.update(status='motion_corroborated_by_depth',source_reference_committed=True,
                          accepted_translation_m=float(np.linalg.norm(measured[1])))
            return measured,'v3_depth_corroborated_motion'
        self.motion_recovery_pending=True
        detail.update(status='motion_proposal_held_for_stopped_recovery',
                      depth_consensus_available=measured is not None)
        return None,'v3_motion_proposal_requires_stopped_recovery'

    def depth_motion_fit(self, depth):
        # Only reached when measured RGB feature registration is unavailable.
        # Reuse the original rank/inlier/residual thresholds, checking both
        # directions. Densify the same depth observation only when necessary.
        checks=[];joint=self.settings['joint_depth'];qualified=[]
        for stride in (6,4,3,2,1):
            source,sn=sparse_surface_samples(self.depth_reference,self.camera,self.extrinsic,stride)
            target,tn=sparse_surface_samples(depth,self.camera,self.extrinsic,stride)
            fitted=fit_depth_se2_clouds(source,target,tn)
            reverse=fit_depth_se2_clouds(target,source,sn) if fitted is not None else None
            cycle=angle=None;accepted=False
            if fitted is not None and reverse is not None:
                cycle=float(np.linalg.norm(reverse[0]@fitted[1]+reverse[1]))
                rotation=reverse[0]@fitted[0]
                angle=abs(float(np.arctan2(rotation[1,0],rotation[0,0])))
                accepted=(max(fitted[3],reverse[3])<=joint.get('maximum_dense_residual_m',.006) and
                    cycle<=joint.get('maximum_cycle_translation_m',.006) and angle<=.008)
            checks.append(dict(stride=stride,source_points=len(source),target_points=len(target),
                forward_accepted=fitted is not None,reverse_accepted=reverse is not None,
                cycle_translation_m=cycle,cycle_yaw_rad=angle,accepted=accepted))
            if accepted:
                # A sparse sampling alias can be bidirectionally consistent.
                # Require another density to recover the same measured SE2;
                # keep the original sparse/dense agreement and residual gates.
                # Never average disagreeing poses or infer translation from a
                # wheel command. Return the finer actual measurement.
                for other_stride,other in qualified:
                    translation=float(np.linalg.norm(fitted[1]-other[1]))
                    rotation=fitted[0]@other[0].T
                    yaw=abs(float(np.arctan2(rotation[1,0],rotation[0,0])))
                    if translation<=joint.get('maximum_sparse_dense_translation_m',.015) and yaw<=.02:
                        self.depth_motion_diagnostic=dict(status='bidirectional_multiscale_depth_consensus',
                            stride=stride,consensus_strides=[other_stride,stride],
                            consensus_translation_m=translation,consensus_yaw_rad=yaw,attempts=checks)
                        return fitted
                qualified.append((stride,fitted))
        self.depth_motion_diagnostic=dict(status='no_bidirectional_multiscale_depth_consensus',
            qualified_strides=[s for s,_ in qualified],attempts=checks)
        return None

    def diagnostics(self):
        result=super().diagnostics()
        result['v3_depth_motion']=self.depth_motion_diagnostic
        result['v3_stopped_depth_recovery']=self.stopped_recovery_diagnostic
        result['v3_motion_commit']=self.motion_commit_diagnostic
        result['pose_recovery_revision']=self.pose_recovery_revision
        result['pose_recovery_event']=self.pose_recovery_event
        return result

    def step(self,frame):
        if self.motion_recovery_pending:
            if frame.time_s<=self.last_time or frame.sequence<=self.last_sequence:
                raise ValueError('Noncausal recovery input')
            self.last_time,self.last_sequence=frame.time_s,frame.sequence
            self.aligned_depth_current=frame.depth_m;self.aligned_frame_current=frame
            self.relocalized=False
            result=Tracking(self.pose.copy(),False,0,'v3_motion_proposal_requires_stopped_recovery')
        else:
            result=super().step(frame)
        if result.tracked:
            self._recovery_proposals=[]
            return result
        settings=self.config['development']['stage2_navigation'].get('v3',{}).get('stopped_depth_recovery',{})
        if (not settings.get('enabled',False) or self.localization_required or
                self.native_reference is None or self._recovery_zero_since is None or
                self._recovery_feedback_time!=frame.time_s):return result
        old,old_desc,reference_time,anchor=self.native_reference
        age=frame.time_s-reference_time
        if not .5<age<=settings['maximum_reference_age_s']:return result
        if frame.time_s-self._recovery_zero_since<settings['minimum_stopped_s']-1e-9:return result
        if self._recovery_reference_time!=reference_time:
            self._recovery_reference_time=reference_time
            self._recovery_attempts=0;self._recovery_proposals=[]
        if self._recovery_attempts>=settings['maximum_attempts']:return result
        self._recovery_attempts+=1
        fit=self.depth_motion_fit(frame.depth_m)
        diagnostic=dict(status='no_original_consensus',reference_time_s=reference_time,
            observation_time_s=frame.time_s,zero_feedback_since_s=self._recovery_zero_since,
            attempt=self._recovery_attempts,source_age_refreshed=False,pose_from_commands=False)
        self.stopped_recovery_diagnostic=diagnostic
        if fit is None:
            self._recovery_proposals=[]
            return result
        rotation,translation,count,residual=fit
        delta=-rotation.T@translation
        yaw=-float(np.arctan2(rotation[1,0],rotation[0,0]))
        # This is a separate stopped relocalization against an unchanged old
        # RGB-D reference. Never rewrite its timestamp to bypass normal VO.
        if (np.linalg.norm(delta)>settings['maximum_translation_m'] or
                abs(yaw)>settings['maximum_yaw_rad']):
            diagnostic['status']='bounded_recovery_motion_rejected'
            self._recovery_proposals=[]
            return result
        c,s=np.cos(anchor[2]),np.sin(anchor[2])
        pose=np.array([*(anchor[:2]+np.array([[c,-s],[s,c]])@delta),wrap(anchor[2]+yaw)])
        if self._recovery_proposals:
            previous=self._recovery_proposals[-1]
            consistent=(np.linalg.norm(pose[:2]-previous[:2])<=settings['maximum_pose_spread_m'] and
                abs(wrap(pose[2]-previous[2]))<=settings['maximum_yaw_spread_rad'])
            if not consistent:
                self._recovery_proposals=[]
        self._recovery_proposals.append(pose)
        diagnostic.update(status='waiting_for_second_stopped_measurement',
            confirmations=len(self._recovery_proposals),measured_pose=pose.tolist())
        if len(self._recovery_proposals)<settings['minimum_confirmations']:return result
        previous_pose=self.pose.copy()
        self.pose=pose
        points,desc=self.native_features()
        self.store_reference(points,desc,frame.time_s,self.feature_pixels)
        self.loss_since=None;self.relocalized=True
        self.motion_recovery_pending=False
        self.pose_recovery_revision+=1
        self.pose_recovery_event=dict(revision=self.pose_recovery_revision,
            time_s=frame.time_s,reference_time_s=reference_time,
            old_pose=previous_pose.tolist(),new_pose=pose.tolist(),
            kind='two_stopped_measured_depth_poses',historical_anchors_changed=False,
            source_age_refreshed=False)
        diagnostic['status']='stopped_depth_reference_recovered'
        diagnostic['source_age_refreshed']=False
        self._recovery_proposals=[]
        return Tracking(pose.copy(),True,count,'v3_stopped_depth_reference_recovered',residual)

    def navigation_pivot_allowed(self, time_s, applied_vw, previous_requested_vw):
        self.motion_evidence.record(time_s,applied_vw,previous_requested_vw)
        p=self.config['execution'];now=float(time_s)
        applied=np.asarray(applied_vw,float)
        requested=None if previous_requested_vw is None else np.asarray(previous_requested_vw,float)
        finite=(applied.shape==(2,) and np.isfinite(applied).all() and requested is not None and
            requested.shape==(2,) and np.isfinite(requested).all())
        valid=bool(self.allow_navigation_pivot and finite and abs(applied[0])<1e-10 and abs(requested[0])<1e-10)
        gap=(self._execution_last_time is None or now<=self._execution_last_time or
            now-self._execution_last_time>p['max_observation_age_s']+1e-9)
        recovery_stopped=finite and np.max(abs(applied))<1e-10 and np.max(abs(requested))<1e-10
        if not recovery_stopped or gap:
            self._recovery_zero_since=now if recovery_stopped else None
            self._recovery_proposals=[]
        elif self._recovery_zero_since is None:self._recovery_zero_since=now
        self._recovery_feedback_time=now
        if gap or not finite:self._last_moving_speed=None
        if finite and not valid:
            self._last_moving_speed=max(abs(applied[0]),abs(requested[0]))
        if not valid:self._execution_zero_since=None;self._pivot_settle=None
        elif gap or self._execution_zero_since is None:
            self._execution_zero_since=now
            speed=p['linear_speed_m_s'] if self._last_moving_speed is None else self._last_moving_speed
            self._pivot_settle=speed/p['linear_acceleration_m_s2']+1/p['observation_hz']
        self._execution_last_time=now
        reference_time=None if self.reference is None else self.reference[3]
        enabled=bool(valid and reference_time is not None and self._execution_zero_since is not None and
            reference_time>=self._execution_zero_since+self._pivot_settle-1e-9 and
            0<now-reference_time<=self.p['max_reference_age_s']+1e-9)
        self.navigation_pivot_diagnostic=dict(enabled=enabled,zero_linear_since_s=self._execution_zero_since,
            conservative_settling_s=self._pivot_settle,reference_time_s=reference_time,
            source='receiver_feedback_and_previous_policy_output',yaw_from_measurements_only=True,
            translation_directly_measured=not enabled,settling_speed_m_s=self._last_moving_speed,
            fixed_speed_cap_used=self._last_moving_speed is None)
        return enabled
