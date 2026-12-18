"""Map-selected startup observations, used only at an unsafe initial turn site.

Small turns acquire real scans without requiring an already certified circle.
Information predictions rank actions only: they never make map cells free.
Every issued prefix and every early braking branch still needs current C1 proof.
"""
import json
import math
import time
from pathlib import Path

import numpy as np

from .curvature_map import ArcChecker, advance
from .motion_lease import discrete_motion_commands, leased_motion_safe
from .waypoint_navigator import wrap
from .startup_route import StartupRoute


class StartupObservation:
    stages = ('observation_brake', 'observation_plan', 'observation_move', 'observation_hold', 'observation_route')

    def __init__(self, config):
        self.config = config
        self.settings = config.get('startup_active_observation', {})
        self.enabled = bool(self.settings.get('enabled'))
        self.initial_rotation_safe = None
        self.active = self.ready = self.failed = False
        self.ready_kind = None
        self.panorama_angle_low = self.panorama_angle_high = 0.
        self.stage = 'observation_brake'
        self.turn_actions = self.translation_actions = self.reverse_actions = 0
        self.turn_travel = self.reverse_distance = 0.
        self.action_id = 0
        self.exploration_actions = 0
        self.interrupted_move_resumes = 0
        self.move_rescans = 0
        self.resume_translation = False
        self.path = np.empty((0, 3))
        self.decision = {}
        self.history = []
        self.observed_views = []
        self.previous_pose = None
        self.offered_at = None
        self.offered = np.zeros(2)
        self.blocked_since = None
        self.last_plan = -math.inf
        self.route = StartupRoute(config)
        self.route_last_sign = 0.
        self.route_search_attempts = self.route_search_skips = 0
        self.route_search_wall_s = 0.
        self.last_route_pose = None
        self.last_route_time = -math.inf
        self.last_route_map = None
        self.committed_rotation_goal = None
        self.committed_rotation_endpoint = None
        if self.enabled:
            mask = json.loads((Path(__file__).parents[1] / config['lidar']['self_occlusion_file']).read_text())
            self.self_ranges = np.array([math.inf if v is None else v for v in mask['self_range_m']])

    def activate(self, pose, t, *, force_translation=False):
        self.active = True
        self.ready = self.failed = False
        self.ready_kind = None
        self.stage = 'observation_brake'
        self.station_yaw = float(pose[2])
        self.station_peeks = set()
        self.force_translation = force_translation
        self.pending_connection = False
        self.route.active = False
        self.resume_translation = False
        self.stopped_since = None
        self.previous_pose = np.asarray(pose, float).copy()
        self.last_plan = -math.inf
        if not self.history: self.history.append(np.asarray(pose, float).copy())

    def cancel(self):
        self.active = False
        self.offered_at = None
        self.route.active = False

    def visibility_gain(self, checker, pose):
        """Predicted visible unknown cells near the turning body; a score only."""
        grid = checker.grid
        reach = int(math.ceil(.55 / grid.resolution))
        xx, yy = np.meshgrid(np.arange(-reach, reach + 1), np.arange(-reach, reach + 1), indexing='ij')
        cells = grid.cells(pose[:2]) + np.column_stack((xx.ravel(), yy.ravel()))
        cells = cells[grid.inside(cells)]
        xy = grid.xy(cells)
        select = (~checker.known[tuple(cells.T)] &
                  (np.linalg.norm(xy - pose[:2], axis=1) <= .50))
        xy = xy[select]
        if not len(xy): return 0.
        cs, sn = math.cos(pose[2]), math.sin(pose[2])
        offset = np.asarray(self.config['lidar']['base_from_lidar_translation_m'])[:2]
        origin = pose[:2] + np.array([[cs, -sn], [sn, cs]]) @ offset
        delta = xy - origin
        bearing = (np.arctan2(delta[:, 1], delta[:, 0]) - pose[2]) % (2 * math.pi)
        beams = np.rint(bearing / (2 * math.pi) * len(self.self_ranges)).astype(int) % len(self.self_ranges)
        visible = self.self_ranges[beams] > np.linalg.norm(delta, axis=1) + .015
        # Known obstacles occlude; unknown cells contribute predicted gain but
        # remain unknown until actual scans arrive at an accepted C1 pose.
        rays = origin + np.linspace(0., 1., 12)[None, :, None] * delta[:, None, :]
        ray_cells = grid.cells(rays)
        inside = grid.inside(ray_cells)
        clipped = np.clip(ray_cells, 0, np.asarray(grid.seen.shape) - 1)
        blocked = checker.occupied[tuple(np.moveaxis(clipped, -1, 0))] | ~inside
        visible &= ~blocked.any(axis=1)
        return float(visible.sum() * grid.resolution ** 2)

    @staticmethod
    def rotation_fraction(checker, pose):
        samples = np.tile(pose, (36, 1))
        samples[:, 2] = np.linspace(-math.pi, math.pi, len(samples), endpoint=False)
        return float(checker.batch_poses(samples, kind='turn').mean())

    def sequence(self, pose, previous, command):
        execution = self.config['execution']
        sequence = discrete_motion_commands(execution, previous, command,
            execution['command_lease_s'] + 1. / execution['control_hz'])
        q = np.asarray(pose, float).copy()
        for velocity in sequence: q = advance(q, velocity, 1. / execution['control_hz'])
        travel = float(np.abs(sequence[:, 0]).sum() / execution['control_hz'])
        turn = float(np.abs(sequence[:, 1]).sum() / execution['control_hz'])
        return q, travel, turn

    def bounded(self, pose, previous, command, remaining_distance):
        q, travel, turn = self.sequence(pose, previous, command)
        if self.kind == 'turn' and self.turn_travel + turn > self.settings['maximum_peek_travel_rad'] + 1e-9:
            return False
        if self.kind == 'turn':
            progress = self.sign * wrap(q[2] - self.start[2])
            return bool(abs(command[0]) < 1e-9 and progress <= self.length + 1e-9
                        and np.linalg.norm(np.asarray(pose)[:2] - self.start[:2]) < .025)
        direction = np.array([math.cos(self.start[2]), math.sin(self.start[2])])
        delta = np.asarray(pose)[:2] - self.start[:2]
        lateral = abs(delta @ np.array([-direction[1], direction[0]]))
        progress = self.sign * ((q[:2] - self.start[:2]) @ direction)
        return bool(abs(command[1]) < 1e-9 and lateral <= .02
                    and abs(wrap(pose[2] - self.start[2])) <= .08
                    and progress <= self.length + 1e-9 and travel <= remaining_distance
                    and (self.sign > 0 or self.reverse_distance + travel <= self.settings['maximum_reverse_m']))

    def choose_command(self, checker, pose, previous, remaining_distance):
        speeds = (.30, .20, .10, .06) if self.kind == 'turn' else (
            self.settings['forward_speed_m_s'] if self.sign > 0 else self.settings['reverse_speed_m_s'], .04, .02)
        if self.kind=='translation' and self.settings.get('precise_short_moves'):speeds=(*speeds,.01)
        for speed in speeds:
            command = np.array([0., self.sign * speed] if self.kind == 'turn' else [self.sign * speed, 0.])
            if self.bounded(pose, previous, command, remaining_distance) and leased_motion_safe(checker, pose, previous, command):
                return command
        return None

    def new_reverse_maneuver(self,distance):
        return distance<0. and (not self.settings.get('goal_directed_route') or self.route_last_sign>=0.)

    def select(self, checker, pose, previous, remaining_distance):
        if self.settings.get('joint_escape_search'):
            return self.select_escape(checker, pose, previous, remaining_distance)
        turns, moves, evaluated = [], [], []
        for side in (1, -1):
            angle = wrap(self.station_yaw + side * self.settings['peek_angle_rad'] - pose[2])
            if (self.force_translation or side in self.station_peeks or self.turn_actions >= self.settings['maximum_peek_actions']
                    or abs(angle) < .025):
                continue
            self.kind = 'turn'; self.sign = float(np.sign(angle)); self.length = abs(angle)
            self.start = np.asarray(pose, float).copy()
            command = self.choose_command(checker, pose, previous, remaining_distance)
            end = advance(pose, [0., angle], 1.)
            gain = self.visibility_gain(checker, end)
            entry = dict(kind='peek', side=side, angle_rad=angle, safe_prefix=command is not None,
                         predicted_unknown_visible_m2=gain)
            evaluated.append(entry)
            if command is not None:
                turns.append((gain, dict(kind='turn', sign=self.sign, length=self.length, side=side, end=end)))
        if self.translation_actions < self.settings['maximum_translation_actions']:
            for distance in (*self.settings['forward_distances_m'],
                             *[-d for d in self.settings['reverse_distances_m']]):
                entry = dict(kind='translation', distance_m=distance)
                evaluated.append(entry)
                if (abs(distance) + .005 > remaining_distance or distance < 0 and
                        (self.reverse_actions >= self.settings['maximum_reverse_actions']
                         and self.new_reverse_maneuver(distance) or
                         self.reverse_distance + abs(distance) > self.settings['maximum_reverse_m'])):
                    entry.update(safe=False, rejection='motion_budget'); continue
                if not checker.motion(pose, [distance, 0.], 1.):
                    entry.update(safe=False, rejection='current_map_body_or_obstacle_sweep'); continue
                self.kind = 'translation'; self.sign = float(np.sign(distance)); self.length = abs(distance)
                self.start = np.asarray(pose, float).copy()
                if self.choose_command(checker, pose, previous, remaining_distance) is None:
                    entry.update(safe=False, rejection='leased_motion_or_braking_budget'); continue
                end = advance(pose, [distance, 0.], 1.)
                coverage = self.rotation_fraction(checker, end)
                full = coverage == 1. and checker.rotation_clear(end[:2])
                gain = self.visibility_gain(checker, end)
                revisit = any(np.linalg.norm(end[:2] - q[:2]) < .035 for q in self.history)
                score = 100. * full + 3. * coverage + 4. * gain - .4 * abs(distance) - .6 * revisit
                entry.update(safe=True, rotation_fraction=coverage, full_rotation=bool(full),
                             predicted_unknown_visible_m2=gain, revisit=bool(revisit), score=score)
                moves.append((score, dict(kind='translation', sign=float(np.sign(distance)),
                                          length=abs(distance), end=end)))
        choices = turns or moves
        self.decision = dict(time_s=float(checker.grid.time),
            policy='safe_left_right_observations_then_joint_forward_reverse_map_ranking',
            candidates=evaluated, chosen=None)
        if not choices: return False
        _, selected = max(choices, key=lambda item: item[0])
        self.kind, self.sign, self.length = selected['kind'], selected['sign'], selected['length']
        self.start = np.asarray(pose, float).copy()
        self.path = np.array([pose, selected['end']])
        self.decision['chosen'] = dict(kind=self.kind, sign=self.sign, length=self.length)
        self.action_id += 1
        if self.kind == 'turn':
            self.turn_actions += 1
            self.station_peeks.add(selected['side'])
        else:
            self.translation_actions += 1
            self.reverse_actions += int(self.new_reverse_maneuver(self.sign))
        return True

    def site_value(self, checker, pose):
        samples = np.tile(pose, (72, 1))
        samples[:, 2] = pose[2] + np.linspace(-math.pi, math.pi, len(samples), endpoint=False)
        known = checker.batch_poses(samples, kind='turn')
        obstacles = ArcChecker(checker.grid).batch_poses(samples, kind='turn')
        full = bool(known.all() and checker.rotation_clear(pose[:2]))
        # A contiguous turning interval is useful; disconnected free headings
        # cannot be reached merely because their fraction is high.
        angles = np.arange(-.6, .601, .03)
        local = np.tile(pose, (len(angles), 1)); local[:, 2] += angles
        safe = checker.batch_poses(local, kind='turn')
        middle = len(angles) // 2; lower = upper = middle
        while lower > 0 and safe[lower - 1]: lower -= 1
        while upper + 1 < len(safe) and safe[upper + 1]: upper += 1
        span = float(angles[upper] - angles[lower]) if safe[middle] else 0.
        gain = self.visibility_gain(checker, pose)
        score = 100. * full + 4. * obstacles.mean() + 3. * known.mean() + span + 4. * gain
        return float(score), dict(full_rotation=full, rotation_fraction=float(known.mean()),
            obstacle_rotation_fraction=float(obstacles.mean()), connected_turn_span_rad=span,
            predicted_unknown_visible_m2=gain)

    def select_escape(self, checker, pose, previous, remaining_distance):
        """Search checked turn/translation connections, execute one action.

        Both signs use the same map and score. Later route segments are only
        proposals: after every stopped scan the entire problem is replanned.
        """
        if self.settings.get('targeted_observation') and self.turn_actions>=2:
            from .startup_information import StartupInformation
            selected=StartupInformation(self,checker,pose,previous,remaining_distance).select()
            if selected is not None:return selected
        evaluated, peeks, moves, explorations = [], [], [], []
        base_score, base_metrics = self.site_value(checker, pose)
        base_clearance=self.obstacle_distance(checker,pose[:2])
        base_metrics['geometric_obstacle_distance_m']=base_clearance
        need_peeks = (len(self.station_peeks) < 2 and not self.force_translation
                      and (self.settings.get('peek_after_relocation')
                           or not self.settings.get('goal_directed_route') or self.translation_actions == 0))
        can_turn = self.turn_actions < self.settings['maximum_peek_actions']
        if need_peeks and can_turn:
            progressive=bool(self.settings.get('progressive_peeks') and self.route_last_sign<0.)
            targets=([(wrap(pose[2]+side*factor*self.settings['peek_angle_rad']),None)
                      for side in (1,-1) for factor in (1,2)] if progressive else
                     [(wrap(self.station_yaw+side*self.settings['peek_angle_rad']),side) for side in (1,-1)])
            for heading,side in targets:
                if progressive:side=('view',round(heading/.04))
                if side in self.station_peeks: continue
                angle = wrap(heading - pose[2])
                if abs(angle) < .025:
                    self.station_peeks.add(side); continue
                end=advance(pose,[0.,angle],1.)
                checked_angle=angle
                if progressive:
                    angles=np.linspace(0.,angle,max(2,int(math.ceil(abs(angle)/.03))+1))
                    sweep=np.tile(pose,(len(angles),1));sweep[:,2]+=angles
                    valid=checker.batch_poses(sweep,kind='turn')
                    blocked=np.flatnonzero(~valid)
                    index=max(0,int(blocked[0])-1) if len(blocked) else len(angles)-1
                    checked_angle=float(angles[index])
                    observed_end=advance(pose,[0.,checked_angle],1.)
                else:observed_end=end
                repeated=progressive and any(np.linalg.norm(pose[:2]-q[:2])<.015
                    and abs(wrap(observed_end[2]-q[2]))<.08 for q in self.observed_views)
                if repeated:
                    evaluated.append(dict(kind='peek',side=side,angle_rad=angle,
                        safe_prefix=False,rejection='nearby_heading_already_observed'))
                    continue
                self.kind = 'turn'; self.start = np.asarray(pose, float).copy()
                self.sign = float(np.sign(angle)); self.length = abs(angle)
                command = self.choose_command(checker, pose, previous, remaining_distance)
                # Rank the actually checked view, not an unreachable yaw
                # beyond a known-space boundary. Native leases still own motion.
                gain = self.visibility_gain(checker, observed_end)
                evaluated.append(dict(kind='peek', side=side, angle_rad=angle,
                    safe_prefix=command is not None, predicted_unknown_visible_m2=gain,
                    checked_view_angle_rad=checked_angle))
                if command is not None:
                    peeks.append((gain+.004*abs(command[1])/.30+.006*abs(checked_angle)/.36-.002*abs(angle),
                        dict(kind='turn', sign=self.sign, length=self.length, side=side, end=end)))
        if self.translation_actions < self.settings['maximum_translation_actions']:
            # Straight and two-segment SE(2) connections share one ranking.
            # Extra headings stay small and within the original turn budget.
            headings = ((0., -.12, .12, -.24, .24)
                        if can_turn and (not need_peeks or not peeks) and not self.pending_connection else (0.,))
            for angle in headings:
                turn_end = advance(pose, [0., angle], 1.)
                if angle and (not checker.motion(pose, [0., angle], 1.) or
                    self.turn_travel + abs(angle) > self.settings['maximum_peek_travel_rad']): continue
                for distance in (*self.settings['forward_distances_m'],
                                 *[-d for d in self.settings['reverse_distances_m']]):
                    entry = dict(kind='translation', distance_m=distance, approach_turn_rad=angle)
                    evaluated.append(entry)
                    if (abs(distance) + .005 > remaining_distance or distance < 0 and
                            (self.reverse_actions >= self.settings['maximum_reverse_actions']
                             and self.new_reverse_maneuver(distance) or
                             self.reverse_distance + abs(distance) > self.settings['maximum_reverse_m'])):
                        entry.update(safe=False, rejection='motion_budget'); continue
                    if not checker.motion(turn_end, [distance, 0.], 1.):
                        entry.update(safe=False, rejection='current_map_body_or_obstacle_sweep'); continue
                    self.kind = 'turn' if angle else 'translation'
                    self.sign = float(np.sign(angle if angle else distance))
                    self.length = abs(angle if angle else distance); self.start = np.asarray(pose, float).copy()
                    if self.choose_command(checker, pose, previous, remaining_distance) is None:
                        entry.update(safe=False, rejection='lease_braking_or_replanning_reserve'); continue
                    end = advance(turn_end, [distance, 0.], 1.)
                    score, metrics = self.site_value(checker, end)
                    clearance=self.obstacle_distance(checker,end[:2])
                    metrics['geometric_obstacle_distance_m']=clearance
                    revisit = any(np.linalg.norm(end[:2] - q[:2]) < .012 for q in self.history)
                    score -= .4 * abs(distance) + .25 * abs(angle) + 1. * revisit
                    entry.update(safe=True, **metrics, revisit=bool(revisit), score=score,
                                 improvement=score-base_score)
                    selected = dict(kind=self.kind, sign=self.sign, length=self.length, side=None,
                        end=turn_end if angle else end, proposed_endpoint=end.tolist(),
                        proposed_distance_m=distance, approach_turn_rad=angle)
                    # Stop-and-scan translations must improve the turning site
                    # or make an unvisited observation. Never translate merely
                    # because a signed distance appears first in the list.
                    if score > base_score + .015 or self.force_translation and not revisit:
                        moves.append((score, selected))
                    elif (self.settings.get('bounded_exploration') and not revisit
                            and self.exploration_actions<2
                            and abs(distance)<=.05
                            and (metrics['predicted_unknown_visible_m2']>
                                 base_metrics['predicted_unknown_visible_m2']+.5*checker.grid.resolution**2
                                 or metrics['connected_turn_span_rad']>
                                 base_metrics['connected_turn_span_rad']+.06
                                 or self.settings.get('clearance_exploration') and clearance>base_clearance+.015)):
                        # Information gain can require a temporary loss of
                        # circle coverage. This ranks already safe actions;
                        # only real subsequent scans may change the map.
                        selected['exploration']=True
                        entry['bounded_exploration_candidate']=True
                        gain=metrics['predicted_unknown_visible_m2']-base_metrics['predicted_unknown_visible_m2']
                        explorations.append((4.*gain+.2*metrics['connected_turn_span_rad']
                                             -.4*abs(distance)-.1*abs(angle)
                                             +(3.*(clearance-base_clearance) if self.settings.get('clearance_exploration') else 0.),selected))
        choices = peeks or moves or explorations
        self.decision = dict(time_s=float(checker.grid.time),
            policy='stopped_scan_then_joint_bidirectional_SE2_escape_search',
            current_site=base_metrics, current_site_score=base_score, candidates=evaluated, chosen=None)
        if not choices: return False
        _, selected = max(choices, key=lambda item: item[0])
        if selected.get('exploration'):self.exploration_actions+=1
        self.kind, self.sign, self.length = selected['kind'], selected['sign'], selected['length']
        self.start = np.asarray(pose, float).copy()
        self.path = np.array([pose, selected['end']])
        self.decision['chosen'] = {key:value for key,value in selected.items() if key != 'end'}
        self.action_id += 1
        if self.kind == 'turn':
            self.turn_actions += 1
            if selected['side'] is not None: self.station_peeks.add(selected['side'])
            else:
                self.pending_connection = True
                self.force_translation = True
        else:
            self.translation_actions += 1
            self.reverse_actions += int(self.new_reverse_maneuver(self.sign))
        return True

    def permits(self, checker, pose, previous, command, t, remaining_distance):
        if self.settings.get('goal_directed_route') and self.stage == 'observation_route':
            return bool(self.enabled and self.active and self.initial_rotation_safe is False
                and self.route.active and self.offered_at == t
                and np.allclose(command,self.offered,rtol=0.,atol=1e-9)
                and -.06-1e-9<=command[0]<0. and abs(command[1])<=.30+1e-9
                and self.sequence(pose,previous,command)[1]<=remaining_distance+1e-9
                and self.reverse_distance+self.sequence(pose,previous,command)[1]<=self.settings['maximum_reverse_m']+1e-9
                and leased_motion_safe(checker,pose,previous,command))
        return bool(self.enabled and self.active and self.initial_rotation_safe is False
                    and self.stage == 'observation_move' and self.kind == 'translation' and self.sign < 0
                    and self.offered_at == t and np.allclose(command, self.offered, rtol=0., atol=1e-9)
                    and abs(command[0]) <= self.settings['reverse_speed_m_s'] + 1e-9
                    and self.bounded(pose, previous, command, remaining_distance)
                    and leased_motion_safe(checker, pose, previous, command))

    def step(self, checker, pose, previous, t, scan_time, scan_valid, remaining_distance,
             remaining_time=math.inf):
        self.offered_at = None
        previous = np.asarray(previous, float)
        if self.previous_pose is not None:
            if self.stage != 'observation_route':
                self.turn_travel += abs(wrap(pose[2] - self.previous_pose[2]))
            if previous[0] < -.005 and not self.settings.get('command_odometry_budget'):
                self.reverse_distance += float(np.linalg.norm(pose[:2] - self.previous_pose[:2]))
        self.previous_pose = np.asarray(pose, float).copy()
        fresh = bool(scan_valid and 0. <= t - scan_time <= .15)
        stopped = np.max(abs(previous)) <= .005
        if self.stage == 'observation_brake':
            if not stopped or not fresh: self.stopped_since = None
            elif self.stopped_since is None: self.stopped_since = t
            elif t - self.stopped_since >= self.settings['settle_s']:
                self.stage = 'observation_plan'
            if self.stage == 'observation_brake': return np.zeros(2), 'startup_observation_brake'
        if self.stage == 'observation_plan':
            if not stopped or not fresh:
                return np.zeros(2), 'startup_observation_wait_current_stopped_scan'
            if not any(np.linalg.norm(pose[:2]-q[:2])<.005 and abs(wrap(pose[2]-q[2]))<.04
                       for q in self.observed_views):
                self.observed_views.append(np.asarray(pose,float).copy())
            if checker.rotation_clear(pose[:2]) and not self.rotation_goal_pending(pose):
                self.committed_rotation_goal=None
                self.committed_rotation_endpoint=None
                self.ready_kind = 'fully_known_circle'
                self.ready = True; self.cancel()
                return np.zeros(2), 'startup_observation_rotation_site_ready'
            if (not self.settings.get('joint_escape_search')
                    and not self.rotation_goal_pending(pose)
                    and self.settings.get('allow_checked_incremental_panorama') and not self.force_translation
                    and len(self.station_peeks) >= 2
                    and self.incremental_survey_available(checker, pose, previous)):
                self.ready_kind = 'known_obstacle_circle_and_current_checked_prefix'
                self.ready = True; self.cancel()
                return np.zeros(2), 'startup_observation_incremental_panorama_ready'
            if t - self.last_plan < .4: return np.zeros(2), 'startup_observation_wait_map'
            self.last_plan = t
            if (self.settings.get('goal_directed_route') and self.turn_actions>=2
                    and self.translation_actions<self.settings['maximum_translation_actions']
                    and self.route_search_due(checker,pose,t,remaining_time)):
                reverse_left=(self.settings['maximum_reverse_m']-self.reverse_distance
                    if self.reverse_actions<self.settings['maximum_reverse_actions'] or self.route_last_sign<0. else 0.)
                search_began=time.monotonic()
                path=self.route.plan(checker,pose,remaining_distance,reverse_left,
                    self.settings['maximum_reverse_actions']-self.reverse_actions,int(self.route_last_sign),
                    max(0.,remaining_time-self.settings.get('panorama_reserve_s',0.)),
                    **(dict(preferred_goal=self.committed_rotation_goal) if self.rotation_goal_pending(pose) else {}))
                self.route_search_wall_s+=time.monotonic()-search_began
                self.route_search_attempts+=1
                self.last_route_pose=np.asarray(pose).copy();self.last_route_time=t
                self.last_route_map=self.route_map_signature(checker)
                if path is not None:
                    if (self.settings.get('retain_rotation_goal') and self.committed_rotation_goal is None
                            and self.route.info.get('fine_fallback_attempted')):
                        self.committed_rotation_goal=path[-1,:2].copy()
                    if (self.committed_rotation_goal is not None
                            and np.linalg.norm(path[-1,:2]-self.committed_rotation_goal)<=.01+1e-9):
                        self.committed_rotation_endpoint=path[-1,:2].copy()
                    self.route.begin(path,t);self.stage='observation_route';self.kind='route'
                    self.route_counted=False;self.action_id+=1;self.path=path.copy()
                    self.decision=dict(time_s=float(checker.grid.time),policy='full_rotation_goal_then_bounded_SE2_route',
                        candidates=[],chosen=dict(kind='route',**self.route.info))
                    return np.zeros(2),'startup_escape_route_ready'
            if not self.select(checker, pose, previous, remaining_distance):
                if (self.settings.get('joint_escape_search') and not self.force_translation
                        and not self.rotation_goal_pending(pose)
                        and self.settings.get('allow_checked_incremental_panorama')
                        and (len(self.station_peeks)>=2 or self.settings.get('goal_directed_route') and self.turn_actions>=2)
                        and self.incremental_survey_available(checker, pose, previous)):
                    self.ready_kind = 'known_obstacle_circle_and_current_checked_prefix'
                    self.ready = True; self.cancel()
                    return np.zeros(2), 'startup_observation_incremental_panorama_ready'
                if self.blocked_since is None: self.blocked_since = t
                self.failed = t - self.blocked_since >= 2.
                return np.zeros(2), 'startup_observation_no_checked_action'
            self.blocked_since = None
            self.started = t
            self.move_rescans = 0
            self.resume_translation = False
            self.stage = 'observation_move'
        if self.stage == 'observation_route':
            if fresh:
                # The goal is ANY certified turn site, not one final lattice
                # point. Stop as soon as the actual braking endpoint qualifies;
                # the subsequent stopped scans must certify it once again.
                stop=self.sequence(pose,previous,[0.,0.])[0]
                if (self.settings.get('admit_reached_rotation_site')
                        and np.linalg.norm(pose[:2]-self.route.path[-1,:2])<.10
                        and checker.rotation_clear(stop[:2])
                        and self.early_site_has_reserve(checker,stop)
                        and leased_motion_safe(checker,pose,previous,[0.,0.])):
                    self.route.info.update(execution_status='full_rotation_site_reached_early',
                        predicted_stop_xy=stop[:2].tolist(),admission_time_s=float(t))
                    self.route.active=False;self.stage='observation_hold';self.kind='translation'
                    self.observe_since=None;self.scan_count=0;self.last_scan=-math.inf
                    return np.zeros(2),'startup_escape_rotation_site_stop'
                command,why=self.route.command(checker,pose,previous,t,remaining_distance,
                    self.settings['maximum_reverse_m']-self.reverse_distance)
                if command[0]<0. and self.route_last_sign>=0.:
                    if self.reverse_actions>=self.settings['maximum_reverse_actions']:command[:]=0.;why='reverse_action_budget'
                    else:self.reverse_actions+=1
                if abs(command[0])>1e-9:self.route_last_sign=float(np.sign(command[0]))
                if command.any():
                    if abs(command[0])>1e-9 and not self.route_counted:
                        self.translation_actions+=1;self.route_counted=True
                    self.offered_at=t;self.offered=command.copy()
                    return command,'startup_escape_route'
                if why.startswith('brake_for_route'):
                    return np.zeros(2),'startup_escape_route_direction_stop'
            self.route.active=False;self.stage='observation_hold';self.kind='translation'
            self.observe_since=None;self.scan_count=0;self.last_scan=-math.inf
        if self.stage == 'observation_move':
            progress = (self.sign * wrap(pose[2] - self.start[2]) if self.kind == 'turn' else
                        self.sign * ((pose[:2] - self.start[:2]) @ [math.cos(self.start[2]), math.sin(self.start[2])]))
            tolerance = .015 if self.kind == 'turn' else .008
            if self.kind=='translation' and self.settings.get('precise_short_moves'):
                tolerance=min(tolerance,.10*self.length)
            command = None
            if fresh and progress < self.length - tolerance and t - self.started < self.settings['action_timeout_s']:
                command = self.choose_command(checker, pose, previous, remaining_distance)
            if command is not None:
                if abs(command[0])>1e-9:self.route_last_sign=float(np.sign(command[0]))
                self.offered_at = t; self.offered = command.copy()
                reason = ('startup_observation_small_turn' if self.kind == 'turn' else
                          'startup_observation_forward' if self.sign > 0 else 'startup_observation_reverse')
                return command, reason
            self.resume_translation = bool(self.settings.get('resume_interrupted_moves')
                and self.kind == 'translation' and fresh
                and progress < self.length - tolerance
                and t - self.started < self.settings['action_timeout_s']
                and self.move_rescans < 2)
            self.stage = 'observation_hold'
            self.observe_since = None
            self.scan_count = 0
            self.last_scan = -math.inf
        if self.stage == 'observation_hold':
            if not stopped or not fresh:
                self.observe_since = None; self.scan_count = 0
            else:
                if self.observe_since is None: self.observe_since = t
                if scan_time >= self.observe_since and scan_time > self.last_scan:
                    self.scan_count += 1; self.last_scan = scan_time
                if t - self.observe_since >= self.settings['observe_s'] and self.scan_count >= 3:
                    if self.resume_translation:
                        self.resume_translation = False
                        self.move_rescans += 1
                        command = self.resume_move(checker, pose, previous, t, remaining_distance)
                        if command is not None:
                            self.interrupted_move_resumes += 1
                            self.stage = 'observation_move'
                            self.offered_at = t; self.offered = command.copy()
                            return command, ('startup_observation_forward' if self.sign > 0
                                             else 'startup_observation_reverse')
                    if self.kind == 'translation':
                        self.history.append(np.asarray(pose, float).copy())
                        self.station_yaw = float(pose[2]); self.station_peeks = set()
                        self.force_translation = False
                        self.pending_connection = False
                    self.stage = 'observation_plan'
                    return np.zeros(2), 'startup_observation_new_scan_ready'
            return np.zeros(2), 'startup_observation_stop_and_scan'
        raise RuntimeError('Unknown active startup stage: ' + self.stage)

    def route_map_signature(self,checker):
        cell=checker.grid.cells(checker.anchor);reach=int(math.ceil(.65/checker.grid.resolution))
        lo=np.maximum(0,cell-reach);hi=np.minimum(checker.known.shape,cell+reach+1)
        region=tuple(slice(a,b) for a,b in zip(lo,hi))
        return np.packbits(np.stack((checker.known[region],checker.occupied[region]))).tobytes()

    def route_search_due(self,checker,pose,t,remaining_time):
        if not self.settings.get('efficient_route_search'):return True
        available=remaining_time-self.settings.get('panorama_reserve_s',0.)
        changed_pose=(self.last_route_pose is None or
            np.linalg.norm(np.asarray(pose)[:2]-self.last_route_pose[:2])>=.0075 or
            abs(wrap(pose[2]-self.last_route_pose[2]))>=.045)
        # A stopped scan with no new viewpoint should not launch the same
        # expensive failed search every 0.4s. Map-only changes get a bounded
        # retry after 2s; new local commands are always checked on this map.
        changed_map=(t-self.last_route_time>=2. and self.route_map_signature(checker)!=self.last_route_map)
        if available>=.45 and (changed_pose or changed_map):return True
        self.route_search_skips+=1
        return False

    def resume_move(self, checker, pose, previous, t, remaining_distance):
        """Finish only the original short target after an interrupted scan.

        The original deadline, direction, endpoint and action counters remain.
        A new full remaining sweep and native lease must both pass this map.
        """
        if (self.kind != 'translation' or self.move_rescans > 2
                or t - self.started >= self.settings['action_timeout_s']
                or np.max(abs(previous)) > .005): return None
        direction = np.array([math.cos(self.start[2]), math.sin(self.start[2])])
        remaining = self.length - self.sign * float((pose[:2] - self.start[:2]) @ direction)
        tolerance = min(.008, .10 * self.length) if self.settings.get('precise_short_moves') else .008
        if remaining <= tolerance or checker.rotation_clear(pose[:2]): return None
        if not checker.motion(pose, [self.sign * remaining, 0.], 1.): return None
        return self.choose_command(checker, pose, previous, remaining_distance)

    def early_site_has_reserve(self,checker,stop):
        if self.rotation_goal_pending(stop):return False
        # Fine connections can traverse narrow, view-dependent C1 certificates.
        # Keep their selected endpoint instead of accepting a site up to 10cm
        # before it solely because this one scan can certify a turn there.
        if (self.settings.get('require_fine_goal_arrival') and self.route.info.get('fine_fallback_attempted')
                and np.linalg.norm(stop[:2]-self.route.path[-1,:2])>.02):return False
        reserve=self.settings.get('early_rotation_reserve_m',0.)
        if reserve<=0. or np.linalg.norm(stop[:2]-self.route.path[-1,:2])<.02:return True
        robust=type(checker)(checker.grid,checker.anchor);robust.margin=checker.margin+reserve
        return robust.rotation_clear(stop[:2])

    def rotation_goal_pending(self,pose):
        # Replanning retains one goal, while the accepted lattice endpoint
        # may be up to 1cm from it. Apply the original 2cm arrival test to
        # that accepted endpoint, as the route follower does. Comparing to
        # different points before and after braking wastes a fresh peek.
        target=self.committed_rotation_goal
        if (target is not None and self.committed_rotation_endpoint is not None
                and np.linalg.norm(self.committed_rotation_endpoint-target)<=.01+1e-9):
            target=self.committed_rotation_endpoint
        return bool(self.settings.get('retain_rotation_goal') and self.committed_rotation_goal is not None
                    and np.linalg.norm(np.asarray(pose)[:2]-target)>.02)

    @staticmethod
    def obstacle_distance(checker,xy):
        # Ranking only: the field never certifies unknown space or a command.
        # Interpolation preserves a useful 2cm retreat inside one 5cm cell.
        from scipy.ndimage import map_coordinates
        point=(np.asarray(xy)-checker.grid.origin)/checker.grid.resolution-.5
        return float(map_coordinates(checker.clearance,point[:,None],order=1,mode='nearest')[0])

    def diagnostics(self):
        return dict(enabled=self.enabled, active=self.active, initial_rotation_safe=self.initial_rotation_safe,
                    turn_actions=self.turn_actions, translation_actions=self.translation_actions,
                    exploration_actions=self.exploration_actions,
                    interrupted_move_resumes=self.interrupted_move_resumes,
                    route_search_attempts=self.route_search_attempts,route_search_skips=self.route_search_skips,
                    route_search_wall_s=self.route_search_wall_s,
                    committed_rotation_goal_xy=(None if self.committed_rotation_goal is None
                                                else self.committed_rotation_goal.tolist()),
                    committed_rotation_endpoint_xy=(None if self.committed_rotation_endpoint is None
                                                    else self.committed_rotation_endpoint.tolist()),
                    reverse_actions=self.reverse_actions, reverse_distance_m=self.reverse_distance,
                    peek_travel_rad=self.turn_travel, action_id=self.action_id,
                    goal_route=self.route.info,
                    last_decision=self.decision, rotation_site_ready=self.ready, panorama_admission=self.ready_kind)

    @staticmethod
    def incremental_survey_available(checker, pose, previous):
        # This is only an admission to an incremental observation attempt.
        # The ordinary obstacle/unknown-risk screen cannot authorize motion:
        # the original strict known-body checker still certifies EVERY lease.
        count = int(math.ceil(2 * math.pi / .03)) + 1
        poses = np.tile(pose, (count, 1)); poses[:, 2] = np.linspace(-math.pi, math.pi, count)
        if not ArcChecker(checker.grid).batch_poses(poses, kind='turn').all(): return False
        return any(leased_motion_safe(checker, pose, previous, [0., sign * speed])
                   for sign in (1, -1) for speed in (.4, .2, .1, .06))
