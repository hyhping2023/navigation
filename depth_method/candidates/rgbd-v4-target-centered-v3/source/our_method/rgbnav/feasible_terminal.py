"""Timing-correct terminal MPC and bounded, fully checked pre-docking recovery."""
import copy
import numpy as np
from scipy.optimize import least_squares
from .relative_pose import matrix, goal_error, wrap
from .terminal_refinement import servo
from .curvature_map import ArcChecker, advance
from .arc_planner import ArcPlanner
from .slam_handoff import pose_vector


class FeasibleTerminalMPC:
    def __init__(self):
        self.knots = 10
        self.knot_s = .6
        self.plan = None
        self.plan_time = None

    def warm_start(self, elapsed):
        """Rebin the shifted 0.6s controls using actual elapsed observation time."""
        if self.plan is None:
            return None
        result = np.zeros_like(self.plan)
        for index in range(self.knots):
            lo, hi = index*self.knot_s+elapsed, (index+1)*self.knot_s+elapsed
            for source in range(self.knots):
                overlap = max(0., min(hi, (source+1)*self.knot_s)-max(lo, source*self.knot_s))
                result[index] += overlap/self.knot_s*self.plan[source]
        return result

    def rollout_dense(self, pose, previous, plan, *, brake=False):
        velocity = np.asarray(previous, float).copy()
        controls = []
        ramp = np.arange(1, 19)[:, None]*[.02, .05]
        for requested in plan:
            commands = velocity+np.clip(requested-velocity, -ramp, ramp)
            controls.append(commands)
            velocity = commands[-1]
        if brake:
            count = max(1, int(np.ceil(max(abs(velocity)/[.02, .05]))))
            stops = velocity+np.clip(-velocity, -np.arange(1, count+1)[:, None]*[.02, .05],
                                    np.arange(1, count+1)[:, None]*[.02, .05])
            controls.append(stops)
        controls = np.concatenate(controls)
        turn = controls[:, 1]/30
        heading = pose[2]+np.cumsum(turn)
        length = controls[:, 0]/30*np.sinc(turn/(2*np.pi))
        poses = np.column_stack((pose[0]+np.cumsum(length*np.cos(heading-turn*.5)),
            pose[1]+np.cumsum(length*np.sin(heading-turn*.5)), wrap(heading)))
        return poses, controls

    def command(self, pose, previous, stamp, checker=None, target=None):
        pose, previous = np.asarray(pose), np.asarray(previous)
        target = np.zeros(3) if target is None else np.asarray(target)
        if checker is not None and not checker.batch_poses([pose]).all():
            return np.zeros(2), dict(reason='current_padded_footprint_blocked', candidates=0)
        guide, q = [], pose.copy()
        for _ in range(self.knots):
            relative = np.linalg.inv(matrix(target))@matrix(q)
            command = servo(goal_error(pose_vector(relative)))
            guide.append(command)
            q = advance(q, command, self.knot_s)
        seeds = [np.asarray(guide)]
        elapsed = 0. if self.plan_time is None else max(0., stamp-self.plan_time)
        if self.plan is not None:
            seeds.append(self.warm_start(elapsed))
        side = -np.sign(pose[1]-target[1]) or 1.
        for direction in [1., -1.]:
            seed = np.zeros((self.knots, 2))
            seed[:, 0] = direction*.06
            seed[:3, 1] = direction*side*.4
            seed[3:7, 1] = -direction*side*.4
            seeds.append(seed)
        def residual(flat):
            plan = flat.reshape(-1, 2)
            dense, _ = self.rollout_dense(pose, previous, plan)
            poses = dense[17::18]
            difference = poses-target
            difference[:, 2] = wrap(difference[:, 2])
            terminal = difference[-1]/[.025, .025, .045]
            running = difference/[.30, .30, 1.2]
            smooth = np.diff(np.vstack((previous, plan)), axis=0)/[.20, 1.2]
            obstacle = .8*checker.obstacle_residual(poses) if checker is not None else np.zeros(0)
            return np.r_[terminal, running.ravel(), .25*smooth.ravel(), .05*(plan/[.1, .6]).ravel(), obstacle]
        lower = np.tile([-.1, -.6], self.knots)
        candidates = []
        for seed in seeds:
            seed = np.clip(seed, [-.099999, -.599999], [.099999, .599999])
            fit = least_squares(residual, seed.ravel(), bounds=(lower, -lower),
                max_nfev=22, ftol=.01, xtol=.003, gtol=.01)
            for plan in [fit.x.reshape(-1, 2), seed]:
                candidates.append((float(np.sum(residual(plan.ravel())**2)), plan))
        # A short verified prefix can acquire a new view even when a full
        # six-second goal-reaching proposal is not yet observable. Its rest
        # of horizon is an actual stop, not an unchecked continuation.
        for v in [-.04, .04]:
            for w in [-.3, 0., .3]:
                plan = np.zeros((self.knots, 2))
                plan[0] = [v, w]
                candidates.append((float(np.sum(residual(plan.ravel())**2)), plan))
        for score, plan in sorted(candidates, key=lambda item: item[0]):
            poses, controls = self.rollout_dense(pose, previous, plan, brake=True)
            if checker is not None and not checker.batch_poses(poses).all():
                continue
            self.plan, self.plan_time = plan.copy(), float(stamp)
            return plan[0].copy(), dict(reason='obstacle_aware_terminal_mpc', cost=score,
                candidates=len(candidates), predicted_terminal_pose=poses[179].tolist(),
                horizon_s=6., warm_start_advance_s=elapsed,
                obstacle_objective=True, full_plan_and_brake_sample_hz=30)
        # A previously safe plan remains a seed, never an unchecked fallback.
        return np.zeros(2), dict(reason='no_safe_terminal_plan', candidates=len(candidates),
            horizon_s=6., obstacle_objective=True, retained_previous_seed=self.plan is not None)


class RecoveryRoute:
    """Bounded search to a pre-docking pose, with signed arc tracking.

    This uses the same map, rectangle margin and unknown-space checks. It does
    not grant a special escape margin or clear occupied cells.
    """
    def __init__(self, config):
        self.config = config
        self.attempts = 0
        self.path = np.empty((0, 3))
        self.cursor = 0
        self.active = False
        self.info = {}

    def plan(self, safety, pose, stamp):
        if self.attempts >= 2:
            return False
        self.attempts += 1
        checker = safety.checker()
        if not checker.batch_poses([pose]).all():
            self.info = dict(reason='recovery_start_not_admissible', attempts=self.attempts)
            return False
        transform = safety.map_from_station
        original = copy.deepcopy(self.config)
        original['forward_navigation']['enabled'] = False
        original['curvature']['planner_max_expansions'] = 6000
        goal_candidates = [[-.25, 0., 0., 0.], [-.40, 0., 0., .02], [-.55, 0., 0., .04]]
        goals = []
        for x, y, heading, cost in goal_candidates:
            if checker.batch_poses([[x, y, heading]], require_known=True).all():
                goal = pose_vector(transform@matrix([x, y, heading]))
                goals.append([*goal, cost])
        if not goals:
            self.info = dict(reason='no_observed_free_predocking_pose', attempts=self.attempts)
            return False
        map_start = pose_vector(transform@matrix(pose))
        inverse = np.linalg.inv(transform)
        class BoundedChecker(ArcChecker):
            def batch_poses(self, poses, **kwargs):
                q = np.asarray(poses).reshape(-1, 3)
                station = np.array([pose_vector(inverse@matrix(p)) for p in q])
                bounded = (np.linalg.norm(station[:, :2], axis=1) <= .75) & (abs(station[:, 2]) <= .80)
                return bounded & super().batch_poses(q, **kwargs)
        native = BoundedChecker(safety.grid)
        def turn_valid(start, heading):
            delta = float(wrap(heading-start[2]))
            return native.motion(start, [0., delta], 1.)
        path, complete, info, selected = ArcPlanner(original).plan(safety.grid, map_start, goals,
            precise=True, retain_goal_rotation=True, budget_s=3., goal_turn_validator=turn_valid,
            checker_factory=BoundedChecker)
        if not complete or len(path) < 2:
            self.info = dict(reason='no_complete_checked_predocking_route', attempts=self.attempts, planner=info)
            return False
        self.path = np.array([pose_vector(inverse@matrix(p)) for p in path])
        self.cursor = 0
        self.started = stamp
        self.active = True
        self.info = dict(reason='checked_predocking_route', attempts=self.attempts,
            route=self.path.tolist(), planner=info, margin_m=checker.margin)
        return True

    def command(self, pose, previous, stamp):
        if stamp-self.started > 15.:
            self.active = False
            return np.zeros(2), dict(reason='predocking_recovery_timeout', attempts=self.attempts)
        while self.cursor < len(self.path)-1:
            a, b = self.path[self.cursor:self.cursor+2]
            angle = float(wrap(b[2]-a[2]))
            chord = b[:2]-a[:2]
            if np.linalg.norm(chord) < 1e-8:
                error = float(wrap(b[2]-pose[2]))
                if abs(error) < .035 and abs(previous[1]) < .04:
                    self.cursor += 1
                    continue
                command = np.array([0., np.clip(1.5*error, -.5, .5)]) if abs(previous[0]) < .01 else np.zeros(2)
                return command, dict(reason='predocking_reserved_turn', cursor=self.cursor)
            direction = np.array([np.cos(a[2]+angle/2), np.sin(a[2]+angle/2)])
            length = float(chord@direction/np.sinc(angle/(2*np.pi)))
            samples = np.array([advance(a, [length, angle], f) for f in np.linspace(0, 1, 50)])
            nearest = int(np.linalg.norm(samples[:, :2]-pose[:2], axis=1).argmin())
            distance = float(np.linalg.norm(b[:2]-pose[:2]))
            if distance < .012 and abs(wrap(b[2]-pose[2])) < .08:
                self.cursor += 1
                continue
            reference = samples[nearest]
            lateral = float(np.cross([np.cos(reference[2]), np.sin(reference[2])], pose[:2]-reference[:2]))
            heading = float(wrap(reference[2]-pose[2]))
            if abs(lateral) > .07 or abs(heading) > .45:
                self.active = False
                return np.zeros(2), dict(reason='predocking_route_deviation', cursor=self.cursor)
            v = np.sign(length)*min(.08, max(.018, .8*distance))*max(.3, np.cos(heading))
            w = np.clip(angle/length*v+2.*heading-4.*v*lateral, -.55, .55)
            return np.array([v, w]), dict(reason='predocking_signed_arc', cursor=self.cursor,
                lateral_error_m=lateral, remaining_edge_m=distance, reverse=bool(v < 0))
        self.active = False
        return np.zeros(2), dict(reason='predocking_pose_reached', attempts=self.attempts)
