"""Calibrated raw gyro / wheel measurements corroborate RGB-D motion.

No GT pose, orientation, world velocity or commanded wheel rate is accepted.
Missing visual geometry cannot be replaced by inertial prediction alone.
"""
from collections import deque
import math
import numpy as np
from scipy.spatial import cKDTree
from rgbdnav.planning import wrap
from .localization import MeasuredPivotSLAM as VisualSLAM

SAMPLE_KEYS={'time_s','gyro_rad_s','accel_m_s2','wheel_positions_rad','valid','source'}

def validate_samples(samples,stamp,settings):
    previous=-math.inf
    for s in samples:
        if (set(s)-{'raw_sensor_time_s'}!=SAMPLE_KEYS or s['source']!='imu_sensor_and_joint_encoders' or s['valid'] is not True or
                ('raw_sensor_time_s' in s and not math.isfinite(s['raw_sensor_time_s']))):
            raise ValueError('Raw IMU and joint encoders required')
        t=float(s['time_s']);values=[*s['gyro_rad_s'],*s['accel_m_s2'],*s['wheel_positions_rad']]
        if len(values)!=8 or not np.isfinite([t,*values]).all() or not previous<t<=stamp+1e-7:
            raise ValueError('Noncausal/nonfinite inertial measurements')
        previous=t
    if samples and stamp-samples[-1]['time_s']>settings['sensor_max_age_s']:
        raise ValueError('Stale inertial measurements')

class MotionBuffer:
    def __init__(self,settings):
        self.p=settings;self.rows=deque(maxlen=3600);self.bias=0.;self.bias_samples=0
        self.last=dict(available=False,reason='no_sensor_samples')

    def add(self,samples,stamp):
        validate_samples(samples,stamp,self.p)
        for s in samples:
            if self.rows and s['time_s']<=self.rows[-1]['time_s']:continue
            self.rows.append(s)

    def delta(self,start,end):
        rows=list(self.rows)
        if len(rows)<2:return None
        # Reference timestamps are camera exposure times, not arrival times.
        before=[s for s in rows if s['time_s']<=start+1e-7]
        after=[s for s in rows if s['time_s']>start+1e-7 and s['time_s']<=end+1e-7]
        if not before or not after:return None
        rows=[before[-1],*after]
        if start-rows[0]['time_s']>self.p['sensor_max_gap_s'] or end-rows[-1]['time_s']>self.p['sensor_max_age_s']:return None
        pose=np.zeros(3);wheel_yaw=0.
        for a,b in zip(rows,rows[1:]):
            dt=b['time_s']-a['time_s']
            if not 0<dt<=self.p['sensor_max_gap_s']:return None
            angles=np.asarray(b['wheel_positions_rad'])-a['wheel_positions_rad']
            left,right=np.arctan2(np.sin(angles),np.cos(angles))*self.p['wheel_radius_m']
            distance=(left+right)/2;wy=(right-left)/self.p['wheel_track_m']
            gyro=.5*(a['gyro_rad_s'][2]+b['gyro_rad_s'][2])-self.bias
            if max(abs(left),abs(right))<1e-5 and abs(gyro)<.025 and self.bias_samples<300:
                self.bias_samples+=1;self.bias+=(gyro+self.bias-self.bias)/self.bias_samples
            yaw=gyro*dt
            pose[:2]+=distance*np.array([math.cos(pose[2]+yaw/2),math.sin(pose[2]+yaw/2)])
            pose[2]=wrap(pose[2]+yaw);wheel_yaw+=wy
        self.last=dict(available=True,delta=pose.tolist(),wheel_yaw_rad=wheel_yaw,
            gyro_bias_rad_s=self.bias,samples=len(rows),reference_time_s=start,observation_time_s=end,
            source='raw_imu_sensor_and_joint_encoder_differences',command_integrated=False)
        return pose

class FusedPivotSLAM(VisualSLAM):
    def __init__(self,config,adapter):
        super().__init__(config,adapter)
        self.fusion=MotionBuffer(config['development']['stage2_navigation']['operable'])
        self.fusion_diagnostic=dict(available=False)
        self.seeded_depth_diagnostic=dict(status='not_used')
        self.translation_handover_diagnostic=dict(status='not_used',ready=False)
        self._handover_pair=None;self._handover_sequence=None;self._handover_tracked=False

    def step(self,frame):
        reference=self.native_reference
        previous_depth=self.depth_reference if reference is not None else None
        result=super().step(frame)
        if self.fusion.p.get('pivot_translation_handover_guard'):
            self._handover_pair=(previous_depth,frame.depth_m,None if reference is None else reference[2],frame.time_s)
            self._handover_tracked=bool(result.tracked)
            self._handover_sequence=frame.sequence
            self.translation_handover_diagnostic=dict(status='not_requested',ready=False,observation_sequence=frame.sequence)
        return result

    def translation_handover_ready(self,frame):
        if not self.fusion.p.get('pivot_translation_handover_guard'):return True
        diagnostic=self.translation_handover_diagnostic
        if diagnostic.get('status') not in ('not_requested','not_used'):
            return bool(diagnostic.get('ready')) and diagnostic.get('observation_sequence')==frame.sequence
        ready=bool(self._handover_tracked and self._handover_sequence==frame.sequence)
        detail=dict(status='current_full_se2_tracked' if ready else 'no_current_tracking')
        if ready and self.stationary_rotation:
            pair=self._handover_pair
            ready=bool(pair is not None and pair[0] is not None and pair[2] is not None and 0<pair[3]-pair[2]<=.5+1e-9)
            if ready:
                from .motion_initialization import measured_pair
                fitted,detail=measured_pair(self,*pair)
                ready=fitted is not None
            else:detail=dict(status='no_fresh_full_se2_reference')
        self.translation_handover_diagnostic=dict(detail,ready=ready,observation_sequence=frame.sequence)
        return ready

    def prepare_motion(self,frame):
        samples=getattr(frame,'motion_samples',None)
        if samples:self.fusion.add(samples,frame.time_s)

    def depth_motion_fit(self,depth):
        fitted=super().depth_motion_fit(depth)
        if fitted is None and self.fusion.p.get('measured_motion_depth_initialization') and self.native_reference is not None:
            frame=getattr(self,'native_frame',None)
            if frame is not None:
                from .motion_initialization import measured_pair
                fitted,self.seeded_depth_diagnostic=measured_pair(self,self.depth_reference,depth,self.native_reference[2],frame.time_s)
                if fitted is not None:
                    self.depth_motion_diagnostic=dict(self.seeded_depth_diagnostic,
                        original_zero_initialization_rejected=True)
        if fitted is None or self.native_reference is None:return fitted
        frame=getattr(self,'native_frame',None)
        if frame is None:return fitted
        measured=self.fusion.delta(self.native_reference[2],frame.time_s)
        if measured is None:return fitted
        r,t,_,_=fitted;visual=np.r_[-r.T@t,-math.atan2(r[1,0],r[0,0])]
        p=self.fusion.p
        if (np.linalg.norm(visual[:2]-measured[:2])>p['sensor_translation_gate_m']+3*p['wheel_distance_noise_m'] or
                abs(wrap(visual[2]-measured[2]))>p['sensor_yaw_gate_rad']+.01):
            self.fusion_diagnostic=dict(self.fusion.last,available=True,fused=False,
                reason='depth_recovery_contradicts_measured_inertial_interval')
            return None
        return fitted

    def validate_native_motion(self,frame,fit,reason,dt):
        accepted,label=super().validate_native_motion(frame,fit,reason,dt)
        if accepted is None:return accepted,label
        reference=self.native_reference[2];estimate=self.fusion.delta(reference,frame.time_s)
        if estimate is None:
            self.fusion_diagnostic=dict(available=False,reason='sensor_interval_unavailable',visual_used=True)
            return accepted,label
        rotation,translation,count,residual=accepted
        visual=np.r_[-rotation.T@translation,-math.atan2(rotation[1,0],rotation[0,0])]
        p=self.fusion.p;translation_error=float(np.linalg.norm(visual[:2]-estimate[:2]));yaw_error=abs(wrap(visual[2]-estimate[2]))
        self.fusion_diagnostic=dict(self.fusion.last,visual_delta=visual.tolist(),
            translation_innovation_m=translation_error,yaw_innovation_rad=yaw_error,
            fused=False,visual_geometry_required=True)
        if (translation_error>p['sensor_translation_gate_m']+p['wheel_distance_noise_m']*3 or
                yaw_error>p['sensor_yaw_gate_rad']+3*p['gyro_noise_rad_s']*max(dt,.1)):
            self.fusion_diagnostic['reason']='visual_inertial_innovation_rejected'
            self.motion_recovery_pending=True
            return None,'v4_visual_inertial_innovation_rejected'
        # Independent sensors reduce high-frequency motion error. Translation
        # retains predominantly measured RGB-D; gyro dominates short yaw.
        fused=visual.copy();fused[:2]=.8*visual[:2]+.2*estimate[:2]
        fused[2]=wrap(visual[2]+.65*wrap(estimate[2]-visual[2]))
        angle=-fused[2];r=np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
        t=-r@fused[:2]
        # Recheck the posterior against real measured depth, including the
        # original rank gate. Fusion cannot make a visually rejected fit valid.
        from rgbd_v2.depth_samples import sparse_surface_samples
        source,_=sparse_surface_samples(self.depth_reference,self.camera,self.extrinsic,6)
        target,normals=sparse_surface_samples(frame.depth_m,self.camera,self.extrinsic,6)
        if min(len(source),len(target))>=80:
            rotated=source.copy();rotated[:,:2]=source[:,:2]@r.T
            projected=rotated.copy();projected[:,:2]+=t
            distance,index=cKDTree(target).query(projected,k=1,workers=1)
            n=normals[index];err=((projected-target[index])*n).sum(1)
            good=(distance<.18)&(abs(err)<.06)
            if good.sum()>=80 and good.mean()>=.35:
                j=np.column_stack((n[:,0],n[:,1],-n[:,0]*rotated[:,1]+n[:,1]*rotated[:,0]))[good]
                weight=np.minimum(1.,.015/np.maximum(abs(err[good]),1e-9))
                rank=float(np.linalg.eigvalsh((j.T*weight)@j/good.sum())[0])
                measured_residual=float(np.median(abs(err[good])))
                if rank>=.002 and measured_residual<=.015:
                    self.fusion_diagnostic.update(fused=True,fused_delta=fused.tolist(),reason='rgbd_gyro_encoder_fused',
                        posterior_depth_residual_m=measured_residual,posterior_rank=rank)
                    return (r,t,int(good.sum()),measured_residual),'v4_rgbd_gyro_encoder_fused'
        self.fusion_diagnostic.update(reason='posterior_depth_check_kept_original_visual',fused=False)
        return accepted,label

    def diagnostics(self):
        return dict(super().diagnostics(),v4_sensor_fusion=self.fusion_diagnostic,
            v4_seeded_depth=self.seeded_depth_diagnostic,
            v4_translation_handover=self.translation_handover_diagnostic)
