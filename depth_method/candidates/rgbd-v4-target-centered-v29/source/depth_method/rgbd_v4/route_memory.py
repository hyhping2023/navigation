"""Remember failed approaches; a destination is not an obstacle.

Records are map anchored and have no timer granting motion. Every candidate
continuation is recertified by the existing reserved-route planner. These
records neither alter occupancy nor replace the native body/braking gate.
"""
import numpy as np
from .action_budget import ActionBudget
from .target import base_points,world_points
from rgbd_v3.transit_clearance import margin


class RouteBudget(ActionBudget):
    def reset(self):
        super().reset()
        self.route_failures=[];self.route_recheck=None;self.continuation=None

    def blocked(self,point,stamp):
        # The old point-only API cannot decide whether an approach is unsafe.
        # RoutePlanner.plan is the mandatory current-map admission instead.
        return False

    def reject(self,reason,stamp,pose,destination,diagnostic):
        super().reject(reason,stamp,pose,None,diagnostic)
        self.last['rejected_destination']=None if destination is None else np.asarray(destination).tolist()

    def remember(self,graph,pose,path,stamp,reason,diagnostic):
        if self.pending is not None or path is None:return
        xy=np.asarray(path,float)
        self.route_failures.append(dict(anchor=int(graph.anchor_id),source_pose=np.asarray(pose,float).copy(),
            path=base_points(np.column_stack((xy,np.zeros(len(xy)))),pose),
            time_s=float(stamp),reason=reason,diagnostic=dict(diagnostic)))

    def current_failures(self,graph):
        result=[]
        for record in self.route_failures:
            pose=graph.source_pose(record['anchor'],record['source_pose'])
            result.append(dict(time_s=record['time_s'],reason=record['reason'],anchor=record['anchor'],
                pose=np.asarray(pose).tolist(),path=world_points(record['path'],pose)[:,:2].tolist(),
                diagnostic=record['diagnostic']))
        return result

    def diagnostics(self):
        result=super().diagnostics()
        result.update(failed_route_count=len(self.route_failures),route_recheck=self.route_recheck,
            continuation=self.continuation,point_blacklist_used=False,time_expiry_grants_route=False)
        return result


def route_proof(routes,path):
    """Validate the original-circle connector and buffered remaining route."""
    if path is None:return False
    path=np.asarray(path,float)
    if len(path)<2 or not np.isfinite(path).all():return False
    if not all(routes.base.segment(a,b) for a,b in zip(path[:-1],path[1:])):return False
    if routes.buffered.clear(path[0]):
        return all(routes.buffered.segment(a,b) for a,b in zip(path[:-1],path[1:]))
    # ReservedRoutes permits just its existing increasing-clearance connector.
    if len(path)<3 or not routes.buffered.clear(path[1]):return False
    length=np.linalg.norm(path[1]-path[0])
    samples=np.linspace(path[0],path[1],max(2,int(np.ceil(length/.005))+1))
    values=np.array([margin(routes.base,q) for q in samples])
    return bool((np.diff(values)>=-1e-6).all() and
        all(routes.buffered.segment(a,b) for a,b in zip(path[1:-1],path[2:])))


class RoutePlanner:
    def __init__(self,routes,budget,graph,stamp):
        self.routes=routes;self.budget=budget;self.graph=graph;self.stamp=stamp

    def __getattr__(self,name):return getattr(self.routes,name)

    def plan(self,start,goal):
        path=self.routes.plan(start,goal)
        passed=route_proof(self.routes,path)
        failures=self.budget.current_failures(self.graph)
        self.budget.route_recheck=dict(time_s=float(self.stamp),route_passed=passed,
            tracking_reserve_m=self.routes.reserve,start=np.asarray(start)[:2].tolist(),
            destination=np.asarray(goal)[:2].tolist(),failed_routes=[dict(r,
                failure_pose_now_has_reserve=bool(self.routes.buffered.clear(r['pose']))) for r in failures],
            current_map_rechecked=True,timer_used=False,free_space_written=False)
        return path if passed else None
