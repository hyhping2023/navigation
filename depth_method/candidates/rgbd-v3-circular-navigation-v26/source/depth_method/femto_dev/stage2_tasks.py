"""Persistent measured-frontier observation tasks; predictions only rank goals."""
import math
import numpy as np
from rgbdnav.planning import wrap
from .stage2_views3d import potential_visibility


class ObservationTasks:
    def __init__(self,settings):
        self.settings=settings
        self.nodes=[]
        self.frontiers=np.empty((0,3))
        self.frontier_epoch=-1
        self.frontier_time=-math.inf

    def update_frontiers(self,grid):
        if (self.frontier_epoch==grid.geometry_epoch and
                grid.time-self.frontier_time<self.settings.get('frontier_interval_s',2.)):
            return
        free=grid.free_voxels();unknown=~(free|grid.occupied)
        frontier=np.zeros_like(free)
        for axis in range(3):
            for step in [-1,1]:
                neighbor=np.roll(unknown,step,axis=axis)
                boundary=[slice(None)]*3;boundary[axis]=0 if step==1 else -1
                neighbor[tuple(boundary)]=False
                frontier|=free&neighbor
        keys=np.column_stack(np.nonzero(frontier))
        limit=self.settings.get('maximum_frontier_samples',512)
        if len(keys)>limit:keys=keys[np.linspace(0,len(keys)-1,limit,dtype=int)]
        self.frontiers=(np.column_stack((grid.xy(keys[:,:2]),grid.z[keys[:,2]]))
                        if len(keys) else np.empty((0,3)))
        self.frontier_epoch=grid.geometry_epoch;self.frontier_time=grid.time

    def score(self,grid,slam,pose):
        self.update_frontiers(grid)
        visible=potential_visibility(grid,pose,self.frontiers)
        coverage=float(visible.sum())/max(1,len(self.frontiers))
        visits=0
        for node in self.nodes:
            old=slam.source_pose(node['anchor_id'],np.asarray(node['pose']))
            if np.linalg.norm(old[:2]-pose[:2])<self.settings.get('visited_radius_m',.20):
                visits+=node['visits']
        return self.settings.get('frontier_weight_m',.25)*coverage-self.settings.get('visit_penalty_m',.10)*min(3,visits)

    def register(self,slam,pose,grid):
        for node in self.nodes:
            old=slam.source_pose(node['anchor_id'],np.asarray(node['pose']))
            if np.linalg.norm(old[:2]-pose[:2])<.10 and abs(wrap(old[2]-pose[2]))<.3:
                node['selected']+=1
                return node['id']
        node=dict(id=(max((n['id'] for n in self.nodes),default=-1)+1),
            purpose='find_target',anchor_id=slam.anchor_id,pose=np.asarray(pose).tolist(),
            created_sequence=grid.source_sequence_now,selected=1,visits=0,
            prediction_authorizes_motion=False)
        self.nodes.append(node)
        self.nodes=self.nodes[-self.settings.get('maximum_tasks',128):]
        return node['id']

    def reached(self,node_id):
        for node in self.nodes:
            if node['id']==node_id:node['visits']+=1

    def diagnostics(self):
        return dict(tasks=self.nodes,measured_frontier_samples=len(self.frontiers),
            source_time_s=self.frontier_time if math.isfinite(self.frontier_time) else None,geometry_epoch=self.frontier_epoch,
            frontiers_are_observation_hypotheses=True,motion_requires_current_3d_sweep=True)
