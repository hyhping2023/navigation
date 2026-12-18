"""One bounded background job; source geometry and timestamps stay attached."""
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np


class BackgroundPerception:
    def __init__(self,perception,semantics):
        self.perception=perception;self.semantics=semantics
        self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix="rgb-target-update")
        self.future=None;self.context=None

    def reset(self):
        if self.future is not None:self.future.result()
        self.future=None;self.context=None

    def submit(self,observation,geometry,category,grid,*,detect,semantic):
        if self.future is not None:return False
        samples=grid._semantic_samples
        # Store world coordinates because the map can grow before consumption.
        samples=(grid.xy(samples[0]),samples[1].copy(),samples[2].copy()) if samples is not None else None
        self.context=(geometry,float(observation.time_s),samples,detect)
        rgb=observation.rgb.copy()
        def work():
            started=time.perf_counter()
            detections=self.perception.detect(rgb,category) if detect else []
            values=self.semantics.score(rgb,category) if semantic else None
            return detections,values,time.perf_counter()-started
        self.future=self.executor.submit(work)
        return True

    def consume(self,target,grid,current_time,maximum_age):
        if self.future is None or not self.future.done():return None
        detections,values,wall=self.future.result();geometry,stamp,samples,detect=self.context
        self.future=None;self.context=None
        age=current_time-stamp
        if age<0:raise RuntimeError("Future perception result")
        dropped=age>maximum_age
        if not dropped:
            if detect:target.update(detections,geometry,stamp)
            if values is not None and samples is not None:
                original=grid._semantic_samples;world,u,weights=samples;cells=grid.cells(world);inside=grid.inside(cells)
                grid._semantic_samples=(cells[inside],u[inside],weights[inside])
                try:grid.add_semantics(values,source_time=stamp)
                finally:grid._semantic_samples=original
        return {"detections":detections if not dropped and detect else [],"semantic_scores":values if not dropped else None,
                "detection_ran":detect and not dropped,"source_time_s":stamp,"age_s":age,
                "wall_s":wall,"dropped_stale_result":dropped}
