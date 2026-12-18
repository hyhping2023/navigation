"""Use existing bearing exploration until an actual target measurement is ready."""
from .view_refresh_policy import ViewRefreshPolicy


class RangeAwareViewPolicy(ViewRefreshPolicy):
    def _observe_current_view(self,frame,pose,stopped):
        observation=self.target.latest_observation
        metric_ready=bool(observation is not None and
            0<=frame.time_s-observation['time_s']<=self.v4['identity_source_age_s'] and
            observation.get('metric_ready',False))
        if self.target.fix is None and not metric_ready:
            # RGB bearings already feed the parent's map-checked observation
            # planner. Missing range cannot demand a stop/retreat, manufacture
            # a metric goal, reset that route or consume its recovery budget.
            self._view_action=None
            return None
        return super()._observe_current_view(frame,pose,stopped)
