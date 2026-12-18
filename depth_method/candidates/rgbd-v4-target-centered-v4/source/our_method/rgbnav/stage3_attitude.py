"""Attitude-only ablation inside R16 stage 3, preserving original position."""
import copy
import time
import numpy as np
from .clearance_recovery import RecoveryChecker
from .relative_pose import wrap
from .stage3_control import Stage3Navigator,primitive
from .stage3_fast_mpc import AnalyticStage3Tracker
from .practical_navigator import PracticalNavigator


class AttitudeStage3Navigator(Stage3Navigator):
    def finish_practical(self,target,t):
        if self.stage3_tracker is None and self.practical_phase!='verify':
            front=self.parking_geometry(target,t)
            if front is None or not self.precision_quality_good:
                return PracticalNavigator.finish_practical(self,target,t)
            if np.max(abs(self.safety_velocity))>.005:
                return self.output([0.,0.],'stage3_common_braking',{})
            self.stage3_started=t;began=time.perf_counter()
            template=getattr(self,'stage3_template',None)
            if template is not None:
                stages=copy.deepcopy(template['tracker_stages']);info=copy.deepcopy(template['reference'])
                info['reused_common_reference']=True
            else:
                goal=self._pose.copy();goal[2]=front['heading_rad']
                stage=primitive(self._pose,'turn',float(wrap(goal[2]-self._pose[2])))
                passed=bool(RecoveryChecker(self._grid).batch_poses(stage.poses,require_known=True).all())
                stages=[stage] if passed else None
                info=dict(passed=passed,goal_map_pose=goal.tolist(),reference_path=stage.poses[::3].tolist(),
                    reference_duration_s=stage.duration,path_m=0.,planned_reversals=0,
                    source='original_locked_C1_heading_at_current_stopped_position',attitude_only=True,
                    original_reserved_position_preserved=True,gt_used=False,setup_wall_s=time.perf_counter()-began)
            self.stage3_reference=info
            self.stage3_tracker=AnalyticStage3Tracker(stages,self.stage3_mode) if stages else False
            # practical_goal and docking_standoff remain exactly as R16 set
            # them. The new tracker commands no positional correction.
        return super().finish_practical(target,t)
