"""Explicit RGB+LiDAR input contract; no simulator pose or semantic IDs."""
from dataclasses import dataclass
import numpy as np
from .contracts import Observation, Geometry


@dataclass(frozen=True)
class LidarObservation(Observation):
    lidar_points: np.ndarray | None = None
    lidar_time_s: float | None = None

    def __post_init__(self):
        super().__post_init__()
        p=self.lidar_points
        if p is None or p.ndim!=2 or p.shape[1]!=3 or len(p)>2000 or p.dtype!=np.float32:
            raise ValueError('Expected a bounded Nx3 float32 cloud in the sensor frame')
        if self.lidar_time_s is None or not np.isfinite(self.lidar_time_s) or not 0<=self.time_s-self.lidar_time_s<=.15:
            raise ValueError('Missing, stale or future laser scan')


@dataclass(frozen=True)
class LidarGeometry(Geometry):
    lidar_points: np.ndarray | None = None
    lidar_time_s: float = 0.
    lidar_diagnostics: dict | None = None


def base_points(points,config):
    """Self returns block observation; dropping them never exposes behind them."""
    p=np.asarray(points,float)
    distance=np.linalg.norm(p,axis=1)
    valid=np.isfinite(p).all(1)&(distance>=config['lidar']['min_range_m'])&(distance<=config['lidar']['max_range_m']+.04)
    p=p[valid]+np.asarray(config['lidar']['base_from_lidar_translation_m'])
    a,b,c,d=config['robot']['footprint_xy_m']
    own=(p[:,0]>=a)&(p[:,0]<=c)&(p[:,1]>=b)&(p[:,1]<=d)
    return p[~own],int(own.sum())
