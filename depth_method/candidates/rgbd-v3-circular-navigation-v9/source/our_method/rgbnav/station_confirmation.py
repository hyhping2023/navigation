"""Consecutive stopped image checks must each satisfy the original geometry.

No extra motion or revised arrival tolerance is introduced. The caller supplies
the SAME current pose, target certificate and observed-image timestamp used by
the decision. A failed check clears the accepted sequence, retaining the rejected
record for diagnosis rather than silently counting a detected mask as arrival.
"""
import numpy as np
from rgbnav.object_front import front_errors


class StationConfirmation:
    def __init__(self,alignment,*,certificate_field='metric_certificate_id',measurement_time_field='metric_measurement_time_s'):
        self.alignment=alignment;self.accepted=[];self.records=[]
        self.certificate_field=certificate_field;self.measurement_time_field=measurement_time_field

    def observe(self,time_s,front,pose,standoff,*,visual_time_s,visual_valid,pose_good,velocity,command):
        reason=None;errors=None;certificate=None
        if front is None or not front.get('geometry_ready') or not front.get('center_complete'):
            reason='geometry_unavailable'
        else:
            certificate=front.get(self.certificate_field)
            finite=all(np.isfinite(np.asarray(value,float)).all() for value in
                (time_s,pose,standoff,velocity,command,front['center_xy'],front['normal_xy'],front['heading_rad']))
            if not finite:reason='nonfinite_station_measurement'
            elif certificate is None:reason=('missing_metric_certificate' if self.certificate_field=='metric_certificate_id' else 'missing_station_identity')
            elif not pose_good:reason='current_pose_unverified'
            elif not visual_valid or visual_time_s!=time_s:reason='missing_current_classified_image'
            elif np.max(abs(np.asarray(velocity)))>.005 or np.max(abs(np.asarray(command)))>1e-9:
                reason='current_robot_not_stopped'
            elif front.get(self.measurement_time_field,float('inf'))>time_s:
                reason='future_geometry'
            else:
                errors=front_errors(front,np.asarray(pose),standoff);f=self.alignment
                if (errors['standoff_m']<=0. or abs(errors['lateral_m'])>f['lateral_tolerance_m']+1e-8
                        or abs(errors['distance_error_m'])>f['distance_tolerance_m']+1e-8
                        or abs(errors['heading_error_rad'])>f['heading_tolerance_rad']
                        or abs(errors['center_bearing_error_rad'])>=.07):reason='current_station_pose_outside_tolerance'
        record=dict(time_s=float(time_s),passed=reason is None,reason=reason,
            certificate=certificate,errors=errors)
        self.records.append(record)
        if reason is not None:
            self.accepted=[];return False
        if self.accepted and self.accepted[-1]['certificate']!=certificate:self.accepted=[]
        if self.accepted and time_s<=self.accepted[-1]['time_s']:
            self.accepted=[];record.update(passed=False,reason='duplicate_or_out_of_order_image');return False
        self.accepted.append(record);return True

    def ready(self,time_s,certificate):
        return (len(self.accepted)>=2 and self.accepted[-1]['certificate']==certificate
            and 0.<=time_s-self.accepted[-1]['time_s']<.6)
