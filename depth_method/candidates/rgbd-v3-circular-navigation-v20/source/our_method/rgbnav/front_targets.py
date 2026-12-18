"""Associated target center plus semantic front-surface pose memory."""
from .curvature_targets import BearingLandmark
from .object_front import FrontPoseMemory, fit_front


class FrontLandmark(BearingLandmark):
    def reset(self):
        super().reset()
        self.front_memory = FrontPoseMemory(self.config['front_alignment'])

    def update(self, detections, geometry, time_s):
        super().update(detections, geometry, time_s)
        if self.last_seen != time_s or not geometry.tracked:
            return
        # Use precisely the instance accepted by causal target association.
        detection = next((d for d in detections if d['mask'] is self.last_mask), None)
        if detection is not None:
            self.front_memory.add(fit_front(detection, geometry, self.K,
                self.config['front_alignment']), time_s)

    def front_pose(self, time_s, *, provisional=False):
        return self.front_memory.estimate(time_s, provisional=provisional)

    def diagnostics(self, time_s):
        result = super().diagnostics(time_s)
        front = self.front_pose(time_s, provisional=True)
        result['front_pose'] = {k: v.tolist() if hasattr(v, 'tolist') else v
            for k, v in front.items()} if front is not None else None
        result['front_rejection'] = self.front_memory.last_rejection
        if self.front_memory.samples:
            sample=self.front_memory.samples[-1]
            result['latest_front_sample']={k:v.tolist() if hasattr(v,'tolist') else v for k,v in sample.items()}
        if self.front_memory.verified is not None:
            result['verified_front_anchor']={k:v.tolist() if hasattr(v,'tolist') else v for k,v in self.front_memory.verified.items()}
        return result
