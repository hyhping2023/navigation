"""Connect the v2 route search to the existing three-stage task interface."""
import numpy as np
from collections import OrderedDict
from time import perf_counter
from rgbdnav.planning import advance,wrap
from .contracts import Query,State
from .planner import Planner


def query_from_report(report):
    if report is None:return Query(State.FREE,'v2_continuous_sweep_certified')
    state=(State(report['v2_state']) if report.get('v2_state') in {s.value for s in State} else
           State.FREE if report['valid'] else State.OUT_OF_MAP if 'out_of_map' in report['reason'] or
           report['reason']=='map_boundary' else State.OCCUPIED if len(report['occupied_xyz']) else State.UNKNOWN)
    return Query(state,report['reason'],occupied_xyz=tuple(map(tuple,report['occupied_xyz'])),
                 missing_xyz=tuple(map(tuple,report['missing_xyz'])))


class NativeRouteChecker:
    def __init__(self,checker):
        self.checker=checker;checker.sync();self.layers=checker.layers
        self.two_plane=getattr(checker,'mode',None)=='two_plane'
        self.projected_map=getattr(checker,'mode',None) in ('two_plane','full_height_single_map')

    def assess(self,pose):
        method=(self.checker.assess_execution if self.checker.v2.get('direct_required_volume_cover',False) else self.checker.assess)
        return query_from_report(method(pose))

    def motion(self,pose,command,duration,evaluation_time_s=None):
        valid,report=self.checker.motion(pose,command,duration,details=True,
                                        evaluation_time_s=evaluation_time_s)
        return valid,query_from_report(report)


class RoutePlannerAdapter:
    def __init__(self,config):
        from femto_dev.stage2_motion_limits import stage2_linear_limit
        self.speed_limit=stage2_linear_limit(config['development']['stage2_navigation'],config['execution'])
        self.settings=config['development']['stage2_navigation']['search']
        self.session=None;self.start_motion_predicate=None
        self.sessions=OrderedDict();self.proposals=OrderedDict()

    def route(self,checker,start,goal,require_yaw=True,max_expansions=None):
        began=perf_counter()
        p=self.settings;start=np.asarray(start,float);goal=np.asarray(goal,float)
        native=NativeRouteChecker(checker)
        projected_map=getattr(native,'projected_map',getattr(native,'two_plane',False))
        key=(id(checker),tuple(goal),bool(require_yaw),max_expansions)
        if self.session is None:self.sessions.clear();self.proposals.clear()
        reuse_distance=p.get('goal_session_reuse_distance_m',0.)
        reuse_yaw=p.get('goal_session_reuse_yaw_rad',0.)
        if not 0<=reuse_distance<=.05 or not 0<=reuse_yaw<=.08:
            raise ValueError('Bounded goal-session reuse distances required')
        reused_goal=False
        if key not in self.sessions and reuse_distance:
            candidates=[]
            for old_key in self.sessions:
                reference=np.asarray(old_key[1])
                distance=float(np.linalg.norm(reference[:2]-goal[:2]))
                if (old_key[0]==key[0] and old_key[2:]==key[2:] and distance<=reuse_distance and
                        abs(wrap(reference[2]-goal[2]))<=reuse_yaw):
                    candidates.append((distance,old_key))
            if candidates:
                key=min(candidates,key=lambda item:item[0])[1];reused_goal=True
        planner=self.sessions.get(key)
        if planner is None:
            planner=Planner(native,horizon_m=p['horizon_m'],primitive_s=p['primitive_s'],
                xy_step=p['xy_key_m'],yaw_step=p['yaw_key_rad'],max_expansions=max_expansions or p['max_expansions'],
                wall_budget_s=p['soft_wall_budget_s'],linear_speeds=p['linear_speeds_m_s'],
                angular_rates=p['angular_rates_rad_s'],turn_rate=p['turn_rate_rad_s'],
                position_tolerance=p['goal_position_tolerance_m'],yaw_tolerance=p['goal_yaw_tolerance_rad'],
                minimum_work_units=checker.v2.get('minimum_search_work_units',0),
                progressive_root_search=checker.v2.get('progressive_root_search',False),
                direct_goal_connection=bool(projected_map and p.get('direct_task_pose_connection',False)),
                linear_speed_limit=self.speed_limit)
            self.sessions[key]=planner
            while len(self.sessions)>8:self.sessions.popitem(last=False)
        planner.checker=native;self.sessions.move_to_end(key);self.session=planner
        if not p.get('resume_same_snapshot',False):planner.session=None
        planner.start_motion_predicate=self.start_motion_predicate
        previous=self.proposals.get(key)
        if (projected_map and p.get('direct_task_pose_connection',False)
                and p.get('fresh_task_connection_on_map_update',False)):
            # A task connector has absolute turn headings and an absolute goal.
            # Reapplying its complete velocity sequence from a moved start
            # repeats the consumed turn and displaces the endpoint. Rebuild
            # this cheap connector on the current map; same-snapshot search
            # continuation below remains available when the budget expires.
            previous=None
        proposal=False
        if (p.get('resume_proposals_across_map_updates',False) and previous and
                previous['map_revision']!=checker.grid.revision and previous['geometry_epoch']==checker.grid.geometry_epoch and
                previous['commands'] and np.linalg.norm(start[:2]-np.asarray(previous['path'][0])[:2])<=p.get('proposal_start_tolerance_m',.05) and
                abs(wrap(start[2]-previous['path'][0][2]))<=p.get('proposal_start_tolerance_rad',.08)):
            command=previous['commands'][0];duration=min(p['primitive_s'],previous['durations_s'][0])
            supported=self.start_motion_predicate is None or self.start_motion_predicate(start,command,duration)
            valid,report=native.motion(start,command,duration) if supported else (False,None)
            if valid:
                # Re-evaluate the current prefix. The rest is only a geometric
                # suggestion and is never marked complete on this new map.
                path=[start];commands=[];durations=[]
                for command,seconds in zip(previous['commands'],previous['durations_s']):
                    commands.append(command);durations.append(seconds);path.append(advance(path[-1],command,seconds))
                result=dict(previous,path=np.asarray(path).tolist(),commands=commands,durations_s=durations,
                    complete=False,route_certified=False,reason='current_prefix_with_reused_route_proposal',
                    map_revision=-1,resumed_same_snapshot=False,search_pending=False)
                proposal=True
            else:self.proposals.pop(key,None)
        if not proposal:result=planner.plan(start,goal,require_yaw)
        two_plane=getattr(native,'two_plane',False)
        result.update(primitive_s=p['primitive_s'],full_body_3d_checked=not two_plane,
            projected_column_veto=False,height_dependent_layered_queries=True,
            geometry_epoch=checker.grid.geometry_epoch,current_map_revision=checker.grid.revision,
            map_revision=-1 if proposal else checker.grid.revision,soft_wall_budget=True,
            exit_reason=result.get('exit_reason',result['reason']),
            resumed_same_snapshot=result.get('resumed_same_snapshot',False),resumed_proposal_tree=proposal,proposal_only=proposal,
            search_pending=result.get('search_pending',False),hypothetical_goal_reached=result['complete'],
            current_start_connector_certified=bool(result['commands']) or result['complete'],
            query_goal_se2=goal.tolist(),requires_goal_yaw=bool(require_yaw),
            goal_session_reused_with_measured_update=reused_goal,session_goal_reference_se2=list(key[1]),
            planning_reference_time_s=checker.grid.time,planning_reference_start_se2=start.tolist(),
            route_method='v2_two_plane_SE2' if two_plane else 'v2_layered_SE2',
            tracking_lookahead_m=p.get('tracking_lookahead_m',0.),
            tracking_turn_tolerance_rad=(.015 if projected_map and p.get('consume_settled_task_turn',False) else 0.),
            tracking_turn_at_current_position=bool(projected_map and p.get('track_task_turns_by_heading',False)),
            progress_m=float(np.linalg.norm(goal[:2]-start[:2])-
                             np.linalg.norm(goal[:2]-np.asarray(result['path'][-1])[:2])))
        # Existing task control expects detailed missing-volume diagnostics.
        if getattr(checker,'mode',None)=='full_height_single_map':
            result.update(route_method='v2_full_height_single_map_SE2',projected_column_veto=True,
                height_dependent_layered_queries=False,full_height_bounds_m=checker.grid.band.tolist(),
                full_body_3d_checked=not checker.grid.ray_rule,free_rule=checker.grid.settings['free_rule'],
                measurement_uncertainty_certified=False)
        if result.get('blocker') is not None:result['blocker']=checker.diagnostic()
        if result['commands'] and not proposal:
            self.proposals[key]=dict(result)
            self.proposals.move_to_end(key)
            while len(self.proposals)>8:self.proposals.popitem(last=False)
        result['elapsed_wall_s']=perf_counter()-began
        return result
