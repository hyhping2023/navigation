"""Same-target mission reference with independently current depth-backed identity."""
import math
from .basin_track import BasinTrack


class BasinMissionTrack(BasinTrack):
    def live(self,pose,stamp):
        result=super().live(pose,stamp)
        if self.aim_source is None:return result
        pixel=result.get('pixel');rgb=self.config['development']['rgb']
        visible=bool(pixel is not None and 0<=pixel[0]<rgb['width'] and 0<=pixel[1]<rgb['height'])
        geometry_age=result.get('source_age_s',math.inf)
        result.update(valid=bool(visible and 0<=result.get('identity_age_s',math.inf)<=self.p['local_source_age_s'] and
            0<=geometry_age<=self.p['transit_memory_s']),
            geometry_reference_scope='same_target_mission_memory',
            geometry_reference_max_age_s=self.p['transit_memory_s'],geometry_timestamp_restamped=False)
        return result
