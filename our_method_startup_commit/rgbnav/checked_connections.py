"""Checked forward connections for target inspection; curved search handles blocked routes."""
import math
import time
import numpy as np
from .arc_planner import checked_arc_prefix
from .clearance_recovery import RecoveryChecker as KnownSpaceChecker
from .waypoint_navigator import wrap


def checked_inspection_connection(grid,pose,goals,*,checker_factory=None):
    started=time.perf_counter();checker=(checker_factory or KnownSpaceChecker)(grid)
    goals=np.asarray(goals,float).reshape(-1,4)
    if not len(goals):return None
    distance=np.linalg.norm(goals[:,:2]-pose[:2],axis=1)
    heading=np.arctan2(goals[:,1]-pose[1],goals[:,0]-pose[0])
    turn=np.abs(np.arctan2(np.sin(heading-pose[2]),np.cos(heading-pose[2])))
    order=np.argsort(distance+.20*turn+goals[:,3])
    for index in order[:16]:
        q=goals[index,:3];length=float(distance[index]);yaw=float(heading[index])
        if length<.03:continue
        count=max(2,int(math.ceil(length/.10))+1)
        points=pose[:2]+np.linspace(0.,1.,count)[:,None]*(q[:2]-pose[:2])
        driving=np.column_stack((points,np.full(count,yaw)))
        # The spacing also prevents the 1.7m transit-horizon truncation from
        # reducing a long line to just its initial in-place turn.
        path=np.vstack((pose,driving,q))
        if not checker.batch_poses(path,require_known=True).all():continue
        checked,rejected=checked_arc_prefix(checker,path)
        if rejected is not None:continue
        return checked,True,dict(planner='known_free_forward_inspection_connection',
            complete=True,wall_s=time.perf_counter()-started,expanded_states=0,
            full_sweep_checked=True,canonical_edge_revalidation=True,
            forward_only_primitives=True,arrival_permission=False,
            reason='known_free_staging_connection',goal_candidates=len(goals)),q.copy()
    return None
