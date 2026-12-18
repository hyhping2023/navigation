"""Resumable forward SE(2) search. Every returned edge has a time horizon."""
import heapq
import math
import time
import numpy as np
from rgbdnav.planning import advance,wrap


class Planner:
    def __init__(self,checker,*,horizon_m=1.5,primitive_s=.75,xy_step=.04,
                 yaw_step=.12,max_expansions=700,wall_budget_s=1.,
                 linear_speeds=(.12,.06),angular_rates=(0.,.3,-.3),turn_rate=.3,
                 position_tolerance=.05,yaw_tolerance=.08,minimum_work_units=0,progressive_root_search=False,
                 direct_goal_connection=False,linear_speed_limit=.12):
        if (not np.isfinite([horizon_m,primitive_s,xy_step,yaw_step,wall_budget_s,
                             turn_rate,position_tolerance,yaw_tolerance]).all() or
                min(horizon_m,primitive_s,xy_step,yaw_step,wall_budget_s,turn_rate,
                    position_tolerance,yaw_tolerance)<=0 or max_expansions<=0 or
                not math.isfinite(linear_speed_limit) or not 0<linear_speed_limit<=.15 or
                not linear_speeds or any(not 0<v<=linear_speed_limit for v in linear_speeds) or
                any(not np.isfinite(w) or abs(w)>.4 for w in angular_rates) or turn_rate>.4):
            raise ValueError('Invalid forward search settings')
        self.checker=checker;self.horizon=horizon_m;self.duration=primitive_s
        self.xy_step=xy_step;self.bins=int(math.ceil(2*math.pi/yaw_step))
        self.limit=max_expansions;self.budget=wall_budget_s
        self.position_tolerance=position_tolerance;self.yaw_tolerance=yaw_tolerance
        self.speed=max(linear_speeds);self.start_motion_predicate=None
        if type(minimum_work_units) is not int or minimum_work_units not in (0,1):raise ValueError('Bounded search work allowance required')
        self.minimum_work_units=minimum_work_units
        self.progressive_root_search=bool(progressive_root_search);self.root_hint=0
        self.direct_goal_connection=bool(direct_goal_connection);self.turn_rate=turn_rate
        self.primitives=[(v,w) for v in linear_speeds for w in angular_rates]+[(0.,turn_rate),(0.,-turn_rate)]
        self.session=None

    def _key(self,q,goal):
        return (*np.rint((q[:2]-goal[:2])/self.xy_step).astype(int),
                int(round(wrap(q[2]-goal[2])*self.bins/(2*math.pi)))%self.bins)

    def _done(self,q,goal,require_yaw):
        return np.linalg.norm(q[:2]-goal[:2])<=self.position_tolerance and (
            not require_yaw or abs(wrap(q[2]-goal[2]))<=self.yaw_tolerance)

    def _token(self,start,goal,require_yaw):
        s=self.checker.layers.snapshot
        return (None if s is None else (s.version,s.time_s),tuple(start),tuple(goal),bool(require_yaw))

    def plan(self,start,goal,require_yaw=True):
        began=time.perf_counter();deadline=began+self.budget;work_units=0
        start=np.asarray(start,float);goal=np.asarray(goal,float)
        if start.shape!=(3,) or goal.shape!=(3,) or not np.isfinite([start,goal]).all():
            raise ValueError('Finite SE2 start and goal required')
        token=self._token(start,goal,require_yaw)
        resumed=self.session is not None and self.session['token']==token
        initial=self.checker.assess(start)
        if not initial.valid:
            self.session=None
            result=self._result([start],[],[],False,0,began,'start_not_certified')
            result.update(blocker=self._blocker(initial),search_pending=initial.state.value in ('PENDING','BUDGET_EXHAUSTED'))
            return result
        def metric(q):
            distance=float(np.linalg.norm(q[:2]-goal[:2]));heading=goal[2]
            if not require_yaw and self.progressive_root_search and distance>self.position_tolerance:
                heading=math.atan2(goal[1]-q[1],goal[0]-q[0])
            angular=abs(wrap(q[2]-heading)) if require_yaw or self.progressive_root_search else 0.
            return distance+.08*angular
        heuristic=lambda q:float(np.linalg.norm(q[:2]-goal[:2])/self.speed)
        if not resumed:
            delta=goal[:2]-start[:2];distance=float(np.linalg.norm(delta))
            straight=((not self.progressive_root_search or self.root_hint==0) and distance>0 and abs(wrap(math.atan2(delta[1],delta[0])-start[2]))<.02 and
                      (not require_yaw or abs(wrap(goal[2]-start[2]))<.02))
            self.session=dict(token=token,nodes=[(start,None,None,0.)],costs={self._key(start,goal):0.},
                queue=[(heuristic(start),0,0.,0)],serial=1,best=0,expanded=0,active=None,
                blocker=None,complete=False,root_hint=self.root_hint,straight=straight,straight_remaining=min(distance,self.horizon)/self.speed,
                straight_path=[start],straight_elapsed=0.)
            if self.direct_goal_connection:
                from .goal_connection import GoalConnection
                self.session['connection']=GoalConnection(start,goal,require_yaw,self.speed,self.turn_rate,self.horizon)
                self.session['straight']=False
        s=self.session;expansions_before=s['expanded'];cutoff=None
        connection=s.get('connection')
        if connection is not None:
            work_units+=connection.run(self.checker,self.duration,deadline,self.minimum_work_units,
                                       self.start_motion_predicate)
            if not connection.failed:
                complete=self._done(connection.path[-1],goal,require_yaw) and not connection.pending
                result=self._result(connection.path,connection.commands,connection.durations,complete,0,began,
                    'task_pose_connection' if complete else 'certified_task_pose_prefix')
                result.update(blocker=None,search_pending=connection.pending,resumed_same_snapshot=resumed,
                    exit_reason='soft_wall_budget_exhausted' if connection.pending else result['reason'])
                s['token']=self._token(start,goal,require_yaw)
                return result
            s['blocker']=connection.blocker
        # Split long connections into bounded work units. A far unknown does
        # not erase the independently certified current prefix.
        while s['straight'] and s['straight_remaining']>1e-10:
            if time.perf_counter()>=deadline and work_units>=self.minimum_work_units:cutoff='soft_wall_budget_exhausted';break
            duration=min(self.duration,s['straight_remaining']);q=s['straight_path'][-1]
            if len(s['straight_path'])==1 and self.start_motion_predicate is not None and not self.start_motion_predicate(q,[self.speed,0.],duration):
                s['straight']=False;break
            snapshot=self.checker.layers.snapshot
            valid,blocker=self.checker.motion(q,[self.speed,0.],duration,
                evaluation_time_s=snapshot.time_s+s['straight_elapsed']+duration)
            work_units+=1
            if not valid:
                s['blocker']=blocker;s['straight']=False
                if self.progressive_root_search:self.root_hint=1
                break
            s['straight_elapsed']+=duration;s['straight_remaining']-=duration
            s['straight_path'].append(advance(q,[self.speed,0.],duration))
        if len(s['straight_path'])>1:
            q=s['straight_path'][-1];complete=self._done(q,goal,require_yaw)
            pending=bool(s['straight'] and s['straight_remaining']>1e-10)
            result=self._result([start,q],[[self.speed,0.]],[s['straight_elapsed']],complete,0,began,
                'straight_connection' if complete else 'certified_straight_prefix')
            result.update(blocker=self._blocker(s['blocker']),search_pending=pending,
                          resumed_same_snapshot=resumed,exit_reason=cutoff or result['reason'])
            s['token']=self._token(start,goal,require_yaw)
            return result
        while (s['queue'] or s['active'] is not None) and not s['complete']:
            if time.perf_counter()>=deadline and work_units>=self.minimum_work_units:cutoff='soft_wall_budget_exhausted';break
            if s['expanded']-expansions_before>=self.limit:cutoff='expansion_limit_exhausted';break
            if s['active'] is None:
                _,_,g,index=heapq.heappop(s['queue']);q=s['nodes'][index][0]
                if g>s['costs'].get(self._key(q,goal),math.inf)+1e-10:continue
                s['expanded']+=1
                if self._done(q,goal,require_yaw):s['best']=index;s['complete']=True;break
                s['active']=(index,g,0)
            index,g,cursor=s['active'];q=s['nodes'][index][0]
            if cursor==len(self.primitives):s['active']=None;continue
            primitive_index=(cursor+s['root_hint'])%len(self.primitives) if index==0 and self.progressive_root_search else cursor
            command=self.primitives[primitive_index];s['active']=(index,g,cursor+1)
            if index==0 and self.start_motion_predicate is not None and not self.start_motion_predicate(q,command,self.duration):continue
            nxt=advance(q,command,self.duration)
            if np.linalg.norm(nxt[:2]-start[:2])>self.horizon:continue
            cost=g+self.duration+(.02 if command[1] else 0.);key=self._key(nxt,goal)
            if cost>=s['costs'].get(key,math.inf):continue
            elapsed=s['nodes'][index][3]+self.duration;snapshot=self.checker.layers.snapshot
            valid,report=self.checker.motion(q,command,self.duration,evaluation_time_s=snapshot.time_s+elapsed)
            work_units+=1
            if index==0 and self.progressive_root_search:
                self.root_hint=0 if valid and metric(nxt)<metric(start)-1e-10 else (primitive_index+1)%len(self.primitives)
            if not valid:s['blocker']=report;continue
            s['costs'][key]=cost;s['nodes'].append((nxt,index,command,elapsed));new=len(s['nodes'])-1
            if metric(nxt)<metric(s['nodes'][s['best']][0]):s['best']=new
            heapq.heappush(s['queue'],(cost+heuristic(nxt),s['serial'],cost,new));s['serial']+=1
        route=[s['best']]
        while s['nodes'][route[-1]][1] is not None:route.append(s['nodes'][route[-1]][1])
        route.reverse();commands=[s['nodes'][i][2] for i in route[1:]]
        result=self._result([s['nodes'][i][0] for i in route],commands,[self.duration]*len(commands),s['complete'],
            s['expanded']-expansions_before,began,'goal_reached' if s['complete'] else 'partial_route' if commands else 'no_certified_progress')
        result.update(blocker=self._blocker(s['blocker']),search_pending=bool(cutoff and not s['complete']),
                      resumed_same_snapshot=resumed,total_expansions=s['expanded'],exit_reason=cutoff or result['reason'])
        if (connection is not None and connection.commands and not result['complete'] and
                np.linalg.norm(connection.path[-1][:2]-start[:2])>1e-8 and
                metric(connection.path[-1])<metric(np.asarray(result['path'][-1]))):
            prefix=self._result(connection.path,connection.commands,connection.durations,False,
                result['expansions'],began,'certified_task_pose_prefix_before_blocker')
            result.update(prefix)
        s['token']=self._token(start,goal,require_yaw)
        return result

    @staticmethod
    def _blocker(query):
        return None if query is None else dict(state=query.state.value,reason=query.reason,layer=query.layer)

    def _result(self,path,commands,durations,complete,expanded,began,reason):
        s=self.checker.layers.snapshot
        return dict(path=np.asarray(path).tolist(),commands=np.asarray(commands).reshape(-1,2).tolist(),
                    durations_s=durations,complete=bool(complete),expansions=expanded,
                    elapsed_wall_s=time.perf_counter()-began,reason=reason,
                    map_revision=None if s is None else s.version.revision,
                    geometry_epoch=None if s is None else s.version.geometry,
                    route_certified=bool(commands) or bool(complete),motion_authority=False,
                    full_height_layered_queries=not getattr(self.checker,'two_plane',False),reverse_allowed=False)
