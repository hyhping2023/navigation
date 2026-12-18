"""Measured pivot readiness uses the observed stopping speed, not the speed cap."""
import numpy as np
from femto_dev.stage2_slam import KeyframeSLAM
from femto_dev.three_stage import fit_depth_se2_clouds
from rgbd_v2.depth_samples import sparse_surface_samples


class MeasuredPivotSLAM(KeyframeSLAM):
    def __init__(self, config, adapter):
        super().__init__(config,adapter)
        self._last_moving_speed=None;self._pivot_settle=None
        self.depth_motion_diagnostic={'status':'not_used'}

    def depth_motion_fit(self, depth):
        # Only reached when measured RGB feature registration is unavailable.
        # Reuse the original rank/inlier/residual thresholds, checking both
        # directions. Densify the same depth observation only when necessary.
        checks=[];joint=self.settings['joint_depth'];qualified=[]
        for stride in (6,4,3,2):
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
        return result

    def navigation_pivot_allowed(self, time_s, applied_vw, previous_requested_vw):
        p=self.config['execution'];now=float(time_s)
        applied=np.asarray(applied_vw,float)
        requested=None if previous_requested_vw is None else np.asarray(previous_requested_vw,float)
        finite=(applied.shape==(2,) and np.isfinite(applied).all() and requested is not None and
            requested.shape==(2,) and np.isfinite(requested).all())
        valid=bool(self.allow_navigation_pivot and finite and abs(applied[0])<1e-10 and abs(requested[0])<1e-10)
        gap=(self._execution_last_time is None or now<=self._execution_last_time or
            now-self._execution_last_time>p['max_observation_age_s']+1e-9)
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
