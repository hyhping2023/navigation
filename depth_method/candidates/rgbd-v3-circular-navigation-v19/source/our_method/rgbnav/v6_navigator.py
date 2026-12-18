"""V6 retains checked rolling navigation and allows measured fine adjustments."""
import numpy as np
from .hierarchical_navigator import HierarchicalNavigator
from .waypoint_navigator import wrap


class V6Navigator(HierarchicalNavigator):
    def termination_check(self, pose, time_s):
        if self.idle_anchor is None:
            self.idle_anchor = np.asarray(pose, float).copy()
            self.last_effective_motion_s = float(time_s)
        settings = self.config['online_mapping']
        translated = (abs(self.last_command[0]) >= settings['effective_command_m_s'] and
            np.linalg.norm(pose[:2]-self.idle_anchor[:2]) >= settings['effective_translation_m'])
        rotated = (abs(self.last_command[1]) >= .04 and abs(wrap(pose[2]-self.idle_anchor[2])) >= .02)
        if translated or rotated:
            self.idle_anchor = np.asarray(pose, float).copy()
            self.last_effective_motion_s = float(time_s)
        if self.failed_station_checks >= self.h.get('max_failed_station_checks', 6):
            return 'target_reacquisition_exhausted', 'target_not_reacquired'
        if time_s-self.last_effective_motion_s >= self.h.get('idle_timeout_s', 3.)-1e-8:
            return 'no_effective_motion_timeout', 'navigation_stalled'
        return None
