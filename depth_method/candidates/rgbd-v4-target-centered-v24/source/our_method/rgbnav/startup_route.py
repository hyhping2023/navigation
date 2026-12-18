"""Bounded bidirectional SE(2) connections to observed full-rotation sites.

This planner and follower are owned only by the first startup stage. Every
saved edge, live command, expiry and early braking branch is checked again.
"""
import heapq
import math
import time

import numpy as np

from .arc_planner import checked_arc_prefix
from .curvature_map import advance
from .motion_lease import leased_motion_safe, discrete_motion_commands
from .rotation_clearance import RotationClearance
from .waypoint_navigator import wrap


def edge_twist(a, b):
    angle = wrap(b[2] - a[2]); direction = np.array([math.cos(a[2]+angle/2),math.sin(a[2]+angle/2)])
    distance = float((b[:2]-a[:2]) @ direction) / float(np.sinc(angle/(2*np.pi)))
    return distance, angle


class StartupRoute:
    def __init__(self, config):
        self.config=config;self.path=np.empty((0,3));self.cursor=0;self.info={}
        self.active=False;self.started=0.;self.reverse_started=False
        self.reserved_reverse=0.;self.selected_goal=None

    def plan(self, checker, pose, distance_left, reverse_left, reverse_actions_left=2,
             initial_direction=0, time_left=math.inf, *, preferred_goal=None):
        began=time.monotonic();self.goals=np.empty((0,2));self.guide_goals=np.empty((0,2))
        settings=self.config.get('startup_active_observation',{})
        efficient=bool(settings.get('efficient_route_search'))
        self.deadline=began+settings.get('route_wall_limit_s',18.) if efficient else math.inf
        cached=None
        if preferred_goal is not None:
            point=np.asarray(preferred_goal,float)
            if not checker.rotation_clear(point):
                self.info=dict(complete=False,reason='committed_goal_requires_current_C1_recertification',
                               wall_s=time.monotonic()-began)
                return None
            cached=point.reshape(1,2)
        path=self.spatial_plan(checker,pose,distance_left,reverse_left,
                               reverse_actions_left,initial_direction,
                               cached_goals=cached,
                               goal_tolerance_m=.01 if preferred_goal is not None else .035,
                               deadline=min(self.deadline,began+8.) if efficient else math.inf)
        if not settings.get('time_aware_route'):
            return path
        path=self.admit_time(checker,path,distance_left,reverse_left,reverse_actions_left,
                             initial_direction,time_left)
        if path is not None or not settings.get('fine_route_fallback') or not len(self.guide_goals):return path
        coarse=dict(self.info)
        path=self.spatial_plan(checker,pose,distance_left,reverse_left,reverse_actions_left,
                               initial_direction,precise=True,cached_goals=self.guide_goals,deadline=self.deadline,
                               goal_tolerance_m=.01 if preferred_goal is not None else .035)
        path=self.admit_time(checker,path,distance_left,reverse_left,reverse_actions_left,
                             initial_direction,time_left)
        self.info.update(coarse_attempt=coarse,fine_fallback_attempted=True,
                         wall_s=time.monotonic()-began)
        return path

    def admit_time(self,checker,path,distance_left,reverse_left,reverse_actions_left,initial_direction,time_left):
        self.info.update(objective='estimated_execution_seconds_over_checked_spatial_proposals',
            available_execution_s=float(time_left) if math.isfinite(time_left) else None)
        if path is None:return None
        from .startup_route_shortcuts import shorten, route_metrics
        path,details=shorten(checker,path,self.goals,distance_left,reverse_left,
                             reverse_actions_left,initial_direction,
                             **(dict(maximum_wall_s=max(0.,min(.8,self.deadline-time.monotonic())),maximum_checks=32)
                                if self.config.get('startup_active_observation',{}).get('efficient_route_search') else {}))
        self.info.update(details)
        self.info['wall_s']+=details['shortcut_wall_s']
        metrics=route_metrics(path,initial_direction)
        if (metrics['distance']>distance_left+1e-9 or metrics['reverse']>reverse_left+1e-9
                or metrics['reverse_actions']>reverse_actions_left):
            self.info.update(complete=False,reason='shortened_route_exceeds_remaining_motion_budget')
            return None
        self.info.update(estimated_execution_s=metrics['seconds'],path_poses=len(path),
            path_length_m=metrics['distance'],reverse_length_m=metrics['reverse'],
            reverse_maneuvers=metrics['reverse_actions'],endpoint_xy=path[-1,:2].tolist())
        if metrics['seconds']>time_left+1e-9:
            self.info.update(complete=False,reason='route_time_would_consume_panorama_reserve')
            return None
        self.reserved_reverse=metrics['reverse'];self.selected_goal=path[-1].copy()
        return path

    def spatial_plan(self, checker, pose, distance_left, reverse_left, reverse_actions_left=2,
                     initial_direction=0, *, precise=False, cached_goals=None, deadline=math.inf,
                     goal_tolerance_m=.035):
        began=time.monotonic();g=checker.grid
        from .startup_route_edges import StartupRouteEdges
        batched=bool(self.config.get('startup_active_observation',{}).get('efficient_route_search'))
        edges=StartupRouteEdges(checker) if batched else None
        # A full-body rotation disk must already be observed. The final exact
        # padded 211-pose test also applies all native obstacle/ray vetoes.
        if cached_goals is None:
            body=type(checker)(g,checker.anchor);body.margin=0.
            circle=RotationClearance(g,body)
            xy=g.xy(np.argwhere(circle.known));distance=np.linalg.norm(xy-pose[:2],axis=1)
            selected=(distance>=.025)&(distance<=min(distance_left,.45))
            selected &= np.linalg.norm(xy-checker.anchor,axis=1)<=checker.settings['maximum_radius_m']
            xy=xy[selected];xy=xy[np.argsort(np.linalg.norm(xy-pose[:2],axis=1))]
            goals=[]
            if batched:
                # Reject impossible sites using necessary headings before the
                # expensive full sweep. Six certified nearby sites bound goal
                # enumeration; a failed bounded search is not a no-path proof.
                hints=xy[:64]
                samples=np.repeat(hints,4,axis=0)
                if len(samples):
                    samples=np.column_stack((samples,np.tile([0.,math.pi/2,math.pi,-math.pi/2],len(hints))))
                    valid=checker.batch_poses(samples,kind='turn').reshape(-1,4).all(1)
                    for point in hints[valid]:
                        if time.monotonic()>=deadline:break
                        if checker.rotation_clear(point):goals.append(point)
                        if len(goals)>=6:break
            else:
                for point in xy[:160]:
                    if checker.rotation_clear(point): goals.append(point)
                    if len(goals)>=20:break
        else:goals=np.asarray(cached_goals).copy()
        self.info=dict(planner='startup_bounded_bidirectional_SE2_to_full_rotation_site',
            goal_candidates=len(goals),complete=False,expanded_states=0,
            maximum_path_m=distance_left,maximum_reverse_m=reverse_left,
            bounded_goal_candidates=6 if batched else 20,
            goal_tolerance_m=goal_tolerance_m,
            search_resolution_m=.015 if precise else .03,search_yaw_step_rad=.10 if precise else .15)
        if not len(goals):return None
        goals=np.asarray(goals)
        self.guide_goals=goals.copy()
        self.goals=goals.copy()
        rotation_cache={}
        search_began=time.monotonic()
        def heuristic(q):
            delta=goals-q[:2];heading=np.arctan2(delta[:,1],delta[:,0])-q[2]
            error=np.abs(np.arctan2(np.sin(heading),np.cos(heading)))
            return float(np.min(np.linalg.norm(delta,axis=1)+.07*np.minimum(error,math.pi-error)))
        def key(q,reverse,direction,blocks):
            # Budgeted search merges nearby states; exact cumulative budgets
            # remain on each admitted node and are never rounded for safety.
            if precise:
                return (round(q[0]/.015),round(q[1]/.015),round(q[2]/.10)%63,
                        round(reverse/.02),direction,blocks)
            return (round(q[0]/.03),round(q[1]/.03),round(q[2]/.15)%42,round(reverse/.03))
        start=np.asarray(pose,float).copy();nodes=[(start,-1,0.,0.,0.,initial_direction,0)]
        costs={key(start,0.,initial_direction,0):0.};queue=[(heuristic(start),0)];found=None
        primitives=[(d,a) for d in (.05,-.03) for a in (0.,-.15,.15)]+[(0.,-.18),(0.,.18)]
        if precise:
            primitives=[(d,a) for d in (.025,-.02) for a in (0.,-.10,.10,-.20,.20)]+[(0.,-.12),(0.,.12)]
        while queue and self.info['expanded_states']<(5000 if precise else 2000):
            if time.monotonic()>=deadline:break
            _,index=heapq.heappop(queue);q,parent,cost,travel,reverse,direction,blocks=nodes[index]
            if cost>costs.get(key(q,reverse,direction,blocks),math.inf)+1e-9:continue
            self.info['expanded_states']+=1
            if self.info['expanded_states']%8==0 and time.monotonic()-search_began>(30. if precise else 15.):break
            if np.linalg.norm(goals-q[:2],axis=1).min()<goal_tolerance_m:
                xy_key=tuple(q[:2])
                if xy_key not in rotation_cache:rotation_cache[xy_key]=checker.rotation_clear(q[:2])
                if rotation_cache[xy_key]:found=index;break
            candidates=[]
            for distance,angle in primitives:
                total=travel+abs(distance);back=reverse+max(0.,-distance)
                if total>distance_left+1e-9 or back>reverse_left+1e-9:continue
                next_direction=int(np.sign(distance)) if distance else direction
                next_blocks=blocks+int(distance<0. and direction>=0)
                if next_blocks>reverse_actions_left:continue
                following=advance(q,[distance,angle],1.);k=key(following,back,next_direction,next_blocks)
                next_cost=cost+abs(distance)*(1.15 if distance<0. else 1.)+.10*abs(angle)+.004
                if next_cost>=costs.get(k,math.inf)-1e-9:continue
                candidates.append((distance,angle,following,k,next_cost,total,back,next_direction,next_blocks))
            valid=(edges.motions(q,[(c[0],c[1]) for c in candidates]) if batched else
                   [checker.batch_poses([c[2]]).all() and checker.motion(q,c[:2],1.) for c in candidates])
            for candidate,safe in zip(candidates,valid):
                distance,angle,following,k,next_cost,total,back,next_direction,next_blocks=candidate
                if not safe or next_cost>=costs.get(k,math.inf)-1e-9:continue
                costs[k]=next_cost;nodes.append((following,index,next_cost,total,back,next_direction,next_blocks))
                heapq.heappush(queue,(next_cost+1.25*heuristic(following),len(nodes)-1))
        self.info['wall_s']=time.monotonic()-began
        if batched:self.info['wall_budget_exhausted']=time.monotonic()>=deadline
        if batched:self.info.update(edges.diagnostics())
        if found is None:return None
        route=[];index=found
        while index>=0:
            route.append(nodes[index][0]);index=nodes[index][1]
        path=np.asarray(route[::-1]);compressed=[path[0]]
        for endpoint in path[1:]:
            if len(compressed)>1:
                d1,a1=edge_twist(compressed[-2],compressed[-1]);d2,a2=edge_twist(compressed[-1],endpoint)
                same_turn=abs(d1)+abs(d2)<1e-9 and a1*a2>0.
                same_arc=(d1*d2>0. and abs(a1/d1-a2/d2)<1e-7)
                if same_turn or same_arc:compressed[-1]=endpoint;continue
            compressed.append(endpoint)
        path=np.asarray(compressed);_,rejected=checked_arc_prefix(checker,path)
        if rejected is not None:return None
        self.info.update(complete=True,path_poses=len(path),path_length_m=nodes[found][3],
            reverse_length_m=nodes[found][4],full_edge_sweeps_checked=True,
            reverse_maneuvers=nodes[found][6],
            endpoint_full_rotation_checked=True,endpoint_xy=path[-1,:2].tolist())
        self.reserved_reverse=nodes[found][4];self.selected_goal=path[-1].copy()
        return path

    def begin(self,path,t):
        self.path=np.asarray(path,float).copy();self.cursor=0;self.active=True;self.started=t
        self.reverse_started=False;self.observe_since=None;self.last_scan=-math.inf;self.scan_count=0

    def command(self,checker,pose,previous,t,remaining_distance,remaining_reverse):
        """Track signed arcs; native leases validate feedback as well as feedforward."""
        while self.cursor<len(self.path)-1:
            a,b=self.path[self.cursor:self.cursor+2];distance,angle=edge_twist(a,b)
            if abs(distance)<1e-8:
                error=wrap(b[2]-pose[2])
                if abs(error)<.025:
                    if np.max(abs(previous))<=.02:
                        self.cursor+=1;continue
                    return np.zeros(2),'brake_for_route_turn_end'
                if abs(previous[0])>.005:return np.zeros(2),'brake_for_route_turn'
                desired=np.array([0.,np.clip(4.*error,-.60,.60)])
                variants=[('feedback',desired)]
                variants.extend(('slow_turn',np.array([0.,np.sign(error)*speed]))
                    for speed in (.30,.20,.10,.06) if speed<abs(desired[1]))
            else:
                curvature=angle/distance
                if abs(curvature)<1e-8:
                    progress=float((pose[:2]-a[:2]) @ [math.cos(a[2]),math.sin(a[2])])
                else:
                    center=a[:2]+np.array([-math.sin(a[2]),math.cos(a[2])])/curvature
                    initial=math.atan2(a[1]-center[1],a[0]-center[0])
                    current=math.atan2(pose[1]-center[1],pose[0]-center[0])
                    progress=wrap(current-initial)/curvature
                fraction=progress/distance
                if fraction>=.94 or np.linalg.norm(pose[:2]-b[:2])<.008:
                    self.cursor+=1;continue
                reference=advance(a,[distance,angle],np.clip(fraction,0.,1.))
                tangent=np.array([math.cos(reference[2]),math.sin(reference[2])])
                lateral=float(np.cross(tangent,pose[:2]-reference[:2]));error=wrap(reference[2]-pose[2])
                if abs(lateral)>.025 or abs(error)>.12:return np.zeros(2),'route_tracking_replan'
                cap=.08 if distance>0 else .06
                if abs(curvature)>1e-8:cap=min(cap,.30/abs(curvature))
                # Stop before a pure turn, direction switch, or route endpoint.
                available=max(0.,abs(distance-progress))
                for j in range(self.cursor+1,len(self.path)-1):
                    d,_=edge_twist(*self.path[j:j+2])
                    if d*distance<=1e-9:break
                    available+=abs(d)
                if distance*previous[0]<-1e-8:return np.zeros(2),'brake_for_route_direction_change'
                speed=min(cap,max(.012,available*3.),max(0.,remaining_distance)*2.)
                if distance<0:speed=min(speed,max(0.,remaining_reverse)*2.)
                v=np.sign(distance)*speed
                # Millimetre ICP jitter must not force a turn when the map
                # certifies straight travel but cannot certify that correction.
                feedback_error=0. if abs(error)<.01 else error
                feedback_lateral=0. if abs(lateral)<.004 else lateral
                desired=np.array([v,np.clip(curvature*v+2.5*feedback_error-4.*v*feedback_lateral,-.30,.30)])
                variants=[('feedback',desired),('feedforward',np.array([v,np.clip(curvature*v,-.30,.30)])),
                          ('straight_checked_prefix',np.array([v,0.]))]
            candidates=[]
            for label,value in variants:
                for factor in (1.,.7,.4):
                    command=value*factor
                    cost=float(np.linalg.norm((command-desired)/[.08,.30]))
                    if abs(desired[0])>1e-9:cost+=.2*(1.-abs(command[0]/desired[0]))
                    candidates.append((cost,label,command))
            for _,label,command in sorted(candidates,key=lambda item:item[0]):
                execution=self.config['execution']
                sequence=discrete_motion_commands(execution,previous,command,
                    execution['command_lease_s']+1./execution['control_hz'])
                travel=float(np.abs(sequence[:,0]).sum()/execution['control_hz'])
                reverse=float(np.maximum(0.,-sequence[:,0]).sum()/execution['control_hz'])
                if travel>remaining_distance+1e-9 or reverse>remaining_reverse+1e-9:continue
                if leased_motion_safe(checker,pose,previous,command):
                    self.info.update(execution_status='route_follow',route_cursor=self.cursor,
                        command_source=label,actual_command_vw=command.tolist())
                    return command,'route_follow'
            self.info.update(execution_status='route_current_map_replan',route_cursor=self.cursor)
            return np.zeros(2),'route_current_map_replan'
        return np.zeros(2),'route_complete'
