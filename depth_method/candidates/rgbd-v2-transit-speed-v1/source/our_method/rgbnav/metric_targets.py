"""Keep measured target-height geometry separate from single-scan-height C1."""
from .front_targets import FrontLandmark
from .metric_front import MetricFrontMemory


class MetricFrontLandmark(FrontLandmark):
    def reset(self):
        super().reset();self.metric_memory=MetricFrontMemory(self.config);self.metric_pose_good=False

    def monocular_front_pose(self,time_s,*,provisional=False):
        return super().front_pose(time_s,provisional=provisional)

    def front_pose(self,time_s,*,provisional=False):
        measured=self.metric_memory.estimate(time_s,visual_stamp=max(self.visual_last_seen,self.last_seen),
            confirmed=self.confirmed(time_s),pose_good=self.metric_pose_good)
        if measured is not None:
            return measured if provisional or measured['ready'] else None
        return self.monocular_front_pose(time_s,provisional=provisional)

    def diagnostics(self,time_s):
        result=super().diagnostics(time_s);result['metric_front_state']=dict(self.metric_memory.stats)
        front=self.metric_memory.front
        result['metric_front']=({k:v.tolist() if hasattr(v,'tolist') else v for k,v in front.items()}
            if front is not None else None)
        return result
