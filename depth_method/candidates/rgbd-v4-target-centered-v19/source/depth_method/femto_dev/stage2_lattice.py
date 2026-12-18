"""Forward SE(2) lattice with full, height-dependent 3D body sweep validity.

No projected occupied or unknown column can veto a search node. Euclidean
distance is only a heuristic. Every returned edge is measured-map certified;
only the separately leased first edge can become an actuator request. Search
trees retained across map updates are explicitly uncertified suggestions;
their paths never acquire a current-map completion or clearance certificate.
"""
import heapq
import itertools
import math
import time
from time import perf_counter
import numpy as np
from rgbdnav.planning import advance, wrap


class BodyLatticePlanner:
    def __init__(self, config):
        self.settings = config['development']['stage2_navigation']['search']
        self.session = None

    def primitives(self):
        p = self.settings
        return [(v,w) for v in p['linear_speeds_m_s'] for w in p['angular_rates_rad_s']] + [
            (0.,p['turn_rate_rad_s']), (0.,-p['turn_rate_rad_s'])]

    def _straight_prefix(self, checker, start, goal, require_yaw, began):
        """One long volume query for an aligned transit corridor.

        Returned nodes retain the ordinary primitive duration. A rejected
        long corridor can only yield a separately rechecked shorter prefix.
        This is a route check, never an actuator lease or docking connector.
        """
        p=self.settings;option=p.get('straight_prefix',{})
        if not option.get('enabled',False) or require_yaw:return None
        delta=goal[:2]-start[:2];forward=np.array([math.cos(start[2]),math.sin(start[2])])
        along=float(delta@forward);lateral=abs(float(delta@np.array([-forward[1],forward[0]])))
        if along<=0 or lateral>p['goal_position_tolerance_m']:return None
        speed=max(p['linear_speeds_m_s']);duration=p['primitive_s'];command=np.array([speed,0.])
        steps=int(math.floor((min(along,p['horizon_m'])+1e-10)/(speed*duration)))
        if steps*speed*duration<option['minimum_length_m']:return None
        predicate=getattr(self,'start_motion_predicate',None)
        if predicate is not None and not predicate(start,command,duration):return None
        query_started=perf_counter();valid,report=checker.motion(start,command,steps*duration,details=True)
        queries=1;blocker=report
        if not valid:
            # Only use the tested prefix strictly before the first rejection.
            failure_time=float(report.get('time_into_motion_s',0.))
            steps=min(steps,int(math.floor((failure_time-1e-9)/duration)))
            if steps*speed*duration<option['minimum_length_m']:return None
            valid,_=checker.motion(start,command,steps*duration,details=True);queries+=1
            if not valid:return None
        geometry_wall_s=perf_counter()-query_started
        path=[advance(start,command,k*duration) for k in range(steps+1)]
        complete=np.linalg.norm(path[-1][:2]-goal[:2])<=p['goal_position_tolerance_m']
        grid=checker.grid;self.session=None
        return dict(path=np.asarray(path).tolist(),commands=[command.tolist() for _ in range(steps)],
            primitive_s=duration,complete=bool(complete),expansions=0,map_revision=grid.revision,
            current_map_revision=grid.revision,geometry_epoch=getattr(grid,'geometry_epoch',0),
            full_body_3d_checked=True,projected_column_veto=False,elapsed_wall_s=time.monotonic()-began,
            soft_wall_budget=True,exit_reason='straight_goal_reached' if complete else 'certified_straight_prefix',
            geometry_queries=queries,geometry_wall_s=geometry_wall_s,prefetch_wall_s=0.,
            resumed_same_snapshot=False,slice_expansions=0,resumed_proposal_tree=False,proposal_only=False,
            search_pending=False,hypothetical_goal_reached=bool(complete),
            planning_reference_time_s=getattr(grid,'time',None),planning_reference_start_se2=start.tolist(),
            current_start_connector_certified=True,query_goal_se2=goal.tolist(),requires_goal_yaw=False,
            progress_m=float(np.linalg.norm(delta)-np.linalg.norm(path[-1][:2]-goal[:2])),
            blocker=checker.diagnostic(blocker) if blocker is not None else None,
            route_method='measured_straight_corridor',tracking_lookahead_m=p.get('tracking_lookahead_m',0.))

    def route(self, checker, start, goal, require_yaw=True, max_expansions=None):
        p = self.settings
        start, goal = np.asarray(start,float), np.asarray(goal,float)
        began = time.monotonic()
        direct=self._straight_prefix(checker,start,goal,require_yaw,began)
        if direct is not None:return direct
        serial = itertools.count()

        def key(q):
            # Circular orientation keys make -pi and +pi the same state.
            n = int(round(2*math.pi/p['yaw_key_rad']))
            if p.get('goal_relative_keys',False):
                # Centre the completion bin on this query's goal. With bins
                # bounded by its completion tolerances, an unaligned start
                # cannot suppress a goal-reaching representative of that bin.
                return (*np.rint((q[:2]-goal[:2])/p['xy_key_m']).astype(int),
                        int(round(wrap(q[2]-goal[2])/(2*math.pi)*n)) % n)
            return (*np.rint(q[:2]/p['xy_key_m']).astype(int),int(round(q[2]/(2*math.pi)*n)) % n)

        def metric(q):
            distance = np.linalg.norm(q[:2]-goal[:2])
            if p.get('heading_follows_position_goal',False) and distance > (
                    p.get('terminal_heading_distance_m',.05) if require_yaw else p['goal_position_tolerance_m']):
                bearing = math.atan2(goal[1]-q[1],goal[0]-q[0])
                angle = abs(wrap(q[2]-bearing))
            else:
                angle = abs(wrap(q[2]-goal[2])) if require_yaw else 0.
            return distance+.08*angle

        def heuristic(q):
            return np.linalg.norm(q[:2]-goal[:2])/max(p['linear_speeds_m_s'])

        nodes = [(start,None,None)]
        costs = {key(start):0.}
        queue = [(heuristic(start),next(serial),0.,0)]
        best = 0
        best_metric = metric(start)
        blocker = None
        blocker_score = math.inf
        complete = False
        expansions = 0
        duration = p['primitive_s']
        limit = p['max_expansions'] if max_expansions is None else max_expansions
        g=checker.grid
        signature=(id(checker),g.revision,getattr(g,'geometry_epoch',0),
            getattr(g,'time',None),getattr(g,'pose_budget',None),
            np.asarray(getattr(g,'current_pose',[])).tobytes(),
            np.asarray(getattr(checker,'anchor',[])).tobytes(),
            start.tobytes(),goal.tobytes(),bool(require_yaw),limit,repr(p))
        resumed=bool(p.get('resume_same_snapshot',False) and self.session is not None and
                     self.session['signature']==signature)
        proposal_key=(id(checker),getattr(g,'geometry_epoch',0),
            np.asarray(getattr(checker,'anchor',[])).tobytes(),goal.tobytes(),bool(require_yaw),limit,repr(p))
        previous=self.session
        resumed_proposal=bool(not resumed and not require_yaw and
            p.get('resume_proposals_across_map_updates',False) and previous is not None and
            previous.get('proposal_key')==proposal_key and previous['queue'] and previous['expansions']<limit and
            np.linalg.norm(start[:2]-previous['origin_start'][:2])<=p['proposal_start_tolerance_m'] and
            abs(wrap(start[2]-previous['origin_start'][2]))<=p['proposal_start_tolerance_rad'])
        proposal_only=False
        origin_start=start.copy();origin_revision=g.revision
        origin_time=getattr(g,'time',None)
        if resumed or resumed_proposal:
            old=self.session
            nodes,costs,queue,serial=old['nodes'],old['costs'],old['queue'],old['serial']
            best,best_metric=old['best'],old['best_metric']
            blocker,blocker_score=old['blocker'],old['blocker_score']
            complete,expansions=old['complete'],old['expansions']
            proposal_only=bool(old.get('proposal_only',False) or resumed_proposal)
            origin_start=old.get('origin_start',start).copy()
            origin_revision=old.get('origin_revision',g.revision)
            origin_time=old.get('origin_time',getattr(g,'time',None))
        slice_start_expansions=expansions
        exit_reason = 'frontier_exhausted'
        geometry_queries = 0
        geometry_wall_s = 0.
        prefetch_wall_s = 0.
        while queue and expansions < limit and not complete:
            if expansions>slice_start_expansions and time.monotonic()-began >= p['soft_wall_budget_s']:
                exit_reason = 'soft_wall_budget_exhausted'
                break
            _,_,cost,index = heapq.heappop(queue)
            pose,_,_ = nodes[index]
            if cost > costs.get(key(pose),math.inf)+1e-8:
                continue
            expansions += 1
            distance = np.linalg.norm(pose[:2]-goal[:2])
            if distance <= p['goal_position_tolerance_m'] and (
                    not require_yaw or abs(wrap(pose[2]-goal[2])) <= p['goal_yaw_tolerance_rad']):
                best = index
                complete = True
                exit_reason = 'goal_reached'
                break
            if np.linalg.norm(pose[:2]-start[:2]) > p['horizon_m']:
                continue
            commands=self.primitives()
            if (require_yaw and p.get('terminal_yaw_connector',False) and
                    distance<=p['goal_position_tolerance_m']):
                remaining=wrap(goal[2]-pose[2])
                angular=float(np.clip(remaining/duration,-p['turn_rate_rad_s'],p['turn_rate_rad_s']))
                if abs(angular)>1e-9:
                    # Keep the same registered duration and angular cap. The
                    # entire residual rotation is proved like every other edge.
                    commands=commands+[(0.,angular)]
            commands = sorted(commands,key=lambda cmd:metric(advance(pose,cmd,duration)))
            if p.get('batch_primitive_proofs',False) and hasattr(checker,'prefetch_motions'):
                query_started=perf_counter()
                checker.prefetch_motions(pose,commands,duration)
                prefetch_wall_s+=perf_counter()-query_started
            for command in commands:
                predicate=getattr(self,'start_motion_predicate',None)
                if index==0 and predicate is not None and not predicate(start,command,duration):
                    continue
                following = advance(pose,command,duration)
                k = key(following)
                turn_penalty = .08*abs(command[1])*duration
                new_cost = cost+duration+turn_penalty
                if new_cost >= costs.get(k,math.inf)-1e-8:
                    continue
                query_started = perf_counter()
                safe, report = checker.motion(pose,command,duration,details=True)
                geometry_wall_s += perf_counter()-query_started
                geometry_queries += 1
                if not safe:
                    score = metric(following)+.02*cost
                    if score < blocker_score:
                        blocker,blocker_score = report,score
                    continue
                costs[k] = new_cost
                nodes.append((following,index,np.asarray(command,float)))
                child = len(nodes)-1
                progress = metric(following)
                if progress < best_metric-1e-8:
                    best,best_metric = child,progress
                heapq.heappush(queue,(new_cost+heuristic(following),next(serial),new_cost,child))
        if not complete and queue and expansions >= limit:
            exit_reason = 'expansion_limit_exhausted'
        if complete:exit_reason='goal_reached'
        if p.get('resume_same_snapshot',False):
            self.session=dict(signature=signature,nodes=nodes,costs=costs,queue=queue,serial=serial,
                best=best,best_metric=best_metric,blocker=blocker,blocker_score=blocker_score,
                complete=complete,expansions=expansions,proposal_key=proposal_key,
                proposal_only=proposal_only,origin_start=origin_start,
                origin_revision=origin_revision,origin_time=origin_time)
        indices = [best]
        while nodes[indices[-1]][1] is not None:
            indices.append(nodes[indices[-1]][1])
        indices.reverse()
        poses = [nodes[i][0] for i in indices]
        commands = [nodes[i][2] for i in indices[1:]]
        progress_m = float(np.linalg.norm(start[:2]-goal[:2])-np.linalg.norm(poses[-1][:2]-goal[:2]))
        return dict(path=np.asarray(poses).tolist(), commands=np.asarray(commands).reshape(-1,2).tolist(),
            primitive_s=duration,complete=bool(complete and not proposal_only),expansions=expansions,
            map_revision=origin_revision if proposal_only else checker.grid.revision,
            current_map_revision=checker.grid.revision,geometry_epoch=getattr(checker.grid,'geometry_epoch',0),
            full_body_3d_checked=not proposal_only,projected_column_veto=False,
            elapsed_wall_s=time.monotonic()-began,soft_wall_budget=True,
            exit_reason=exit_reason,geometry_queries=geometry_queries,geometry_wall_s=geometry_wall_s,
            prefetch_wall_s=prefetch_wall_s,
            resumed_same_snapshot=resumed,slice_expansions=expansions-slice_start_expansions,
            resumed_proposal_tree=resumed_proposal,proposal_only=proposal_only,
            search_pending=bool(queue and not complete and expansions<limit),
            hypothetical_goal_reached=bool(complete),
            planning_reference_time_s=origin_time,planning_reference_start_se2=origin_start.tolist(),
            current_start_connector_certified=not proposal_only,
            query_goal_se2=goal.tolist(),requires_goal_yaw=bool(require_yaw),
            progress_m=progress_m,blocker=checker.diagnostic(blocker) if blocker is not None and not proposal_only else None,
            tracking_lookahead_m=p.get('tracking_lookahead_m',0.))


def route_waypoint(route, pose):
    if route is None or len(route['path']) < 2:
        return None
    path = np.asarray(route['path'])
    distance = np.linalg.norm(path[:,:2]-pose[:2],axis=1)+.04*np.abs(
        np.arctan2(np.sin(path[:,2]-pose[2]),np.cos(path[:,2]-pose[2])))
    index = min(int(np.argmin(distance))+1,len(path)-1)
    # Follow several samples of the same straight/curved primitive rather
    # than decelerating toward every 4.5--9 cm discretization point. Do not
    # skip an in-place turn, reversal or change in curvature. The controller
    # still checks its actual commanded sweep and every native brake.
    lookahead=float(route.get('tracking_lookahead_m',0.))
    commands=np.asarray(route.get('commands',[])).reshape(-1,2)
    turn_tolerance=float(route.get('tracking_turn_tolerance_rad',0.))
    heading_turn=bool(route.get('tracking_turn_at_current_position',False))
    position_tolerance=.05 if heading_turn else .015
    if (turn_tolerance>0 and index<len(path)-1 and len(commands)==len(path)-1 and
            commands[index-1,0]==0 and commands[index,0]>0 and
            np.linalg.norm(path[index,:2]-pose[:2])<=position_tolerance and
            abs(wrap(path[index,2]-pose[2]))<=turn_tolerance):
        # Match the controller's settled-turn deadband. Without consuming
        # this waypoint it returns no command and asks for an unrelated view.
        # Only guidance advances; the actual forward sweep is checked anew.
        index+=1
    if (heading_turn and len(commands)==len(path)-1 and commands[index-1,0]==0 and
            np.linalg.norm(path[index,:2]-pose[:2])<=position_tolerance):
        # Native deceleration can move a few centimetres after a turn starts.
        # A turn specifies yaw, not a request to drive back to that old XY.
        # Current-pose rotation and the actuator's residual motion are still
        # independently checked by the current sweep and native brake gates.
        return np.array([*pose[:2],path[index,2]])
    if lookahead>0 and len(commands)==len(path)-1 and commands[index-1,0]>0:
        length=float(np.linalg.norm(path[index,:2]-pose[:2]))
        first=commands[index-1]
        while index<len(path)-1 and length<lookahead:
            following=commands[index]
            if following[0]<=0 or abs(following[1]/following[0]-first[1]/first[0])>1e-6:break
            length+=float(np.linalg.norm(path[index+1,:2]-path[index,:2]));index+=1
    return path[index]
