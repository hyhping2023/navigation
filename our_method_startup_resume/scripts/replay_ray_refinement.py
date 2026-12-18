"""Rebuild query certificates from original saved raw scans and source poses."""
from types import SimpleNamespace
import numpy as np
from rgbnav.ray_refinement import RayRefinement,RayView,independent
from rgbnav.laser_front import laser_pose_quality


class RayReplay:
    def __init__(self,folder,history,config):
        self.folder=folder;self.config=config
        self.by_time={float(row['time_s']):row for row in history}
        self.cache={}

    def source(self,stamp):
        stamp=float(stamp)
        if stamp not in self.cache:
            row=self.by_time.get(stamp)
            if row is None:raise ValueError('Missing original ray-certificate source timestamp')
            with np.load(self.folder/f"frame_{row['frame']:06d}.npz") as data:
                geometry=SimpleNamespace(tracked=row['tracked'],map_from_base=data['map_from_base'].copy(),
                    lidar_points=data['lidar_points'].copy(),lidar_time_s=float(data['lidar_time_s']),
                    lidar_diagnostics=row.get('lidar_pose',row['mapping_state'].get('laser_pose_matching',{})))
            self.cache[stamp]=geometry
        return self.cache[stamp]

    def context(self,row,snapshot):
        if not self.config.get('ray_refinement',{}).get('enabled'):return None
        if 'ray_refinement_history_times_s' not in snapshot:raise ValueError('Missing saved ray-certificate source times')
        context=RayRefinement(self.config);context.update(self.source(row['time_s']),row['time_s'])
        if bool(snapshot['ray_refinement_current_valid'])!=(context.current is not None):
            raise ValueError('Current certificate eligibility disagrees with original scan')
        times=np.asarray(snapshot['ray_refinement_history_times_s'],float)
        if (len(times)>30 or len(set(times))!=len(times) or np.any(np.diff(times)<=0.)
                or (context.current is None and len(times))):raise ValueError('Invalid source-view history')
        views=[]
        for stamp in times:
            if not 0.<=row['time_s']-stamp<=5.+1e-8:raise ValueError('Stale/future certificate source')
            geometry=self.source(stamp)
            if not laser_pose_quality(geometry,stamp,self.config['axis_docking']):raise ValueError('Invalid source-pose quality')
            view=RayView(geometry,self.config)
            if not view.valid or abs(view.time-stamp)>1e-8:raise ValueError('Invalid original source scan')
            if views and not independent(view.pose,views[-1].pose):raise ValueError('Repeated source pose is not an independent view')
            views.append(view)
        context.history=views
        return context
