"""Opt-in controllers inside R16's third stage; no station teaching or GT.

Both new modes commit to the same checked C1/RGB-centered route. Only the
tracker differs. Original navigation, visual confirmation and output safety
remain inherited from PracticalNavigator.
"""
import time
import copy
import numpy as np
from scipy.optimize import minimize

from .clearance_recovery import RecoveryChecker
from .curvature_map import advance
from .practical_navigator import PracticalNavigator
from .relative_pose import wrap
from .staged_parking import ParkingStage, stopped_profile, StagedParkingMPC


def primitive(start, kind, amount):
    channel = 0 if kind == 'drive' else 1
    profile = stopped_profile(amount, .12 if channel == 0 else .7,
                              .02 if channel == 0 else .05)*np.sign(amount)
    controls = np.zeros((len(profile), 2)); controls[:, channel] = profile
    q, poses = np.asarray(start, float).copy(), [np.asarray(start, float).copy()]
    for u in controls:
        q = advance(q, u, 1/30); poses.append(q)
    return ParkingStage(kind, int(np.sign(amount)) if channel == 0 else 0,
                        np.asarray(poses), controls)


def checked_route(start, goal, checker, budget_s=.25):
    """Small fixed candidate set, at most one gear change and full 30 Hz check."""
    began = time.perf_counter(); start, goal = np.asarray(start), np.asarray(goal)
    delta = goal[:2]-start[:2]; length = float(np.linalg.norm(delta)); candidates = []
    def add(strokes):
        q, stages = start.copy(), []
        for heading, distance in strokes:
            angle = float(wrap(heading-q[2]))
            if abs(angle) > 1e-6:
                s = primitive(q, 'turn', angle); stages.append(s); q = s.poses[-1]
            if abs(distance) > 1e-6:
                s = primitive(q, 'drive', distance); stages.append(s); q = s.poses[-1]
        angle = float(wrap(goal[2]-q[2]))
        if abs(angle)>1e-6: stages.append(primitive(q, 'turn', angle))
        if not stages: stages.append(primitive(q, 'turn', 0.))
        gears = [s.gear for s in stages if s.gear]
        switches = sum(a!=b for a,b in zip(gears,gears[1:])); distance = sum(abs(d) for _,d in strokes)
        duration = sum(s.duration for s in stages)
        if duration<=12. and distance<=.45:
            candidates.append((duration+2*switches+distance, stages, switches, distance))
    if length<.008:
        add([])
    else:
        bearing = np.arctan2(delta[1],delta[0])
        for gear in [1,-1]: add([(float(wrap(bearing+(np.pi if gear<0 else 0))),gear*length)])
        headings = goal[2]+np.array([-.55,-.3,0.,.3,.55])
        for gear in [1,-1]:
            for a in headings:
                for b in headings:
                    basis = np.array([[gear*np.cos(a),-gear*np.cos(b)],
                                      [gear*np.sin(a),-gear*np.sin(b)]])
                    if abs(np.linalg.det(basis))<.05: continue
                    d = np.linalg.solve(basis,delta)
                    if min(d)>=.015 and sum(d)<=.45: add([(a,gear*d[0]),(b,-gear*d[1])])
    checked=0
    for _,stages,switches,distance in sorted(candidates,key=lambda x:x[0]):
        if time.perf_counter()-began>budget_s: break
        q=np.concatenate([s.poses for s in stages]); checked+=1
        if np.max(abs(wrap(q[:,2]-goal[2])))>1.05: continue
        if checker.batch_poses(q,require_known=True).all():
            return stages,dict(passed=True,checked_candidates=checked,path_m=distance,
                planned_reversals=switches,reference_duration_s=sum(s.duration for s in stages),
                setup_wall_s=time.perf_counter()-began,goal_map_pose=goal.tolist(),
                reference_path=q[::3].tolist())
    return [],dict(passed=False,checked_candidates=checked,setup_wall_s=time.perf_counter()-began,
                   reason='no_checked_stage3_route',goal_map_pose=goal.tolist())


class Stage3Tracker:
    def __init__(self,stages,mode):
        self.stages=stages;self.mode=mode;self.index=0;self.started=None
        self.previous_plan=None;self.done=False;self.failed=None

    def command(self,pose,velocity,stamp,checker):
        began=time.perf_counter();pose=np.asarray(pose);velocity=np.asarray(velocity)
        if self.started is None:self.started=stamp
        if self.done or self.failed:return np.zeros(2),dict(done=self.done,failure=self.failed)
        stage=self.stages[self.index];elapsed=stamp-self.started
        difference=stage.poses[-1]-pose;difference[2]=wrap(difference[2])
        near=(np.linalg.norm(difference[:2])<.012 and abs(difference[2])<.025)
        if elapsed>=stage.duration-.1 and near and abs(velocity[0])<.008 and abs(velocity[1])<.035:
            self.index+=1;self.previous_plan=None
            if self.index==len(self.stages):
                self.done=True;return np.zeros(2),dict(done=True,controller_wall_s=time.perf_counter()-began)
            self.started=stamp;elapsed=0.;stage=self.stages[self.index]
        if elapsed>stage.duration+2.5:
            self.failed='stage3_tracking_timeout';return np.zeros(2),dict(failure=self.failed)
        end=stage.poses[-1];heading=float(wrap(end[2]-pose[2]))
        if stage.kind=='turn':
            remaining=max(0.,abs(heading)-.008)
            speed=min(.7,np.sqrt(.15**2+3.*remaining)-.15)
            servo=np.array([0.,np.copysign(speed,heading)]) if abs(heading)>.012 else np.zeros(2)
        else:
            tangent=np.array([np.cos(end[2]),np.sin(end[2])]);delta=end[:2]-pose[:2]
            along=float(delta@tangent);lateral=float(tangent[0]*(pose[1]-end[1])-tangent[1]*(pose[0]-end[0]))
            speed=min(.12,np.sqrt(.06**2+1.2*max(0.,stage.gear*along-.005))-.06)
            servo=np.array([stage.gear*speed,np.clip(2.8*heading-4.*stage.gear*speed*lateral,-.5,.5)])
        command=servo.copy();solver=dict(used=False)
        if self.mode=='servo_mpc':
            command,solver=self.mpc(pose,velocity,stage,elapsed,servo,checker)
        return command,dict(stage_index=self.index,stage_kind=stage.kind,stage_gear=stage.gear,
            controller_wall_s=time.perf_counter()-began,servo_vw=servo.tolist(),solver=solver,done=False)

    def mpc(self,pose,velocity,stage,elapsed,servo,checker):
        """Bounded 0.8 s tracking solve with exact 30 Hz actuator rollout."""
        began=time.perf_counter();horizon=8;budget=.025
        indices=np.minimum(((elapsed+np.arange(1,horizon+1)*.1)*30).astype(int),len(stage.poses)-1)
        references=stage.poses[indices]
        lower=np.tile([0.,-.7] if stage.gear>=0 else [-.12,-.7],(horizon,1)).astype(float)
        upper=np.tile([.12,.7] if stage.gear>=0 else [0.,.7],(horizon,1)).astype(float)
        if stage.kind=='turn':lower[:,0]=-.000001;upper[:,0]=.000001
        seed=np.tile(servo,(horizon,1))
        if self.previous_plan is not None:seed=np.vstack([self.previous_plan[1:],self.previous_plan[-1]])
        seed=np.clip(seed,lower,upper)
        best=[float('inf'),seed.copy()];calls=0
        class Deadline(Exception):pass
        def objective(flat):
            nonlocal calls
            if time.perf_counter()-began>budget:raise Deadline()
            calls+=1;plan=flat.reshape(-1,2)
            poses,_=StagedParkingMPC.rollout(pose,velocity,plan)
            error=poses[2::3]-references;error[:,2]=wrap(error[:,2])
            smooth=np.diff(np.vstack([velocity,plan]),axis=0)
            value=float(np.sum((error/[.03,.025,.06])**2)+.10*np.sum((smooth/[.08,.4])**2)
                        +.03*np.sum(((plan-servo)/[.12,.7])**2))
            if value<best[0]:best[:]=[value,plan.copy()]
            return value
        deadline=False
        try:
            fit=minimize(objective,seed.ravel(),method='L-BFGS-B',bounds=list(zip(lower.ravel(),upper.ravel())),
                         options=dict(maxiter=4,maxfun=100,ftol=1e-5))
            candidate=fit.x.reshape(-1,2)
        except Deadline:
            deadline=True;candidate=best[1]
        poses,_=StagedParkingMPC.rollout(pose,velocity,candidate,brake=True)
        checked=bool(checker.batch_poses(poses,require_known=True).all())
        # A deadline rejects the unfinished solve; no stale unchecked command.
        accepted=checked and not deadline
        self.previous_plan=candidate if accepted else None
        command=candidate[0].copy() if accepted else servo.copy()
        if stage.kind=='turn':command[0]=0.
        return command,dict(used=accepted,deadline=deadline,prediction_checked=checked,
            evaluations=calls,solve_and_check_wall_s=time.perf_counter()-began,
            fallback='current_servo_through_original_safety' if not accepted else None)


class Stage3Navigator(PracticalNavigator):
    """Installed on a copied R16 navigator only at the common stage-3 fork."""
    def install_stage3(self,mode):
        self.stage3_mode=mode;self.stage3_tracker=None;self.stage3_reference=None
        self.stage3_started=None;self.stage3_original_goal=self.practical_goal.copy()

    def finish_practical(self,target,t):
        if self.practical_phase=='verify':return super().finish_practical(target,t)
        front=self.parking_geometry(target,t)
        if front is None or not self.precision_quality_good:return super().finish_practical(target,t)
        if np.max(abs(self.safety_velocity))>.005 and self.stage3_tracker is None:
            return self.output([0.,0.],'stage3_common_braking',{})
        if self.stage3_tracker is None:
            self.stage3_started=t;began=time.perf_counter();checker=RecoveryChecker(self._grid)
            minimum=max(min(self.docking['standoffs_m']),self.depth_guard_floor,
                        front.get('minimum_target_standoff_m',0.))
            normal=front['normal_xy'];center=front['center_xy'];selected=None
            # Same fixed candidate order and geometry for the two new trackers.
            template=getattr(self,'stage3_template',None)
            if template is not None:
                goal=template['goal'];stages=template['tracker_stages'];info=copy.deepcopy(template['reference'])
                info['reused_common_reference']=True
                if stages:selected=(goal,stages,info,template['distance'])
            else:
                for distance in minimum+np.arange(5)*.025:
                    goal=np.r_[center+distance*normal,front['heading_rad']]
                    stages,info=checked_route(self._pose,goal,checker,budget_s=max(.01,.30-(time.perf_counter()-began)))
                    if stages:selected=(goal,stages,info,float(distance));break
                    if time.perf_counter()-began>.30:break
            if selected is None:
                self.stage3_reference=dict(info,setup_wall_s=time.perf_counter()-began)
                # Keep the original final alignment available when a precise
                # positional route is not admitted. Record this fallback.
                self.stage3_tracker=False
                result=super().finish_practical(target,t)
                result['stage3_control']=dict(mode=self.stage3_mode,fallback='original_stage3_no_checked_route',reference=self.stage3_reference)
                return result
            goal,stages,info,distance=selected
            self.stage3_reference=dict(info,setup_wall_s=time.perf_counter()-began,standoff_m=distance,
                source='locked_original_C1_edge_and_RGB_target_center',gt_used=False)
            self.stage3_tracker=Stage3Tracker(stages,self.stage3_mode)
            self.practical_goal=goal.copy();self.goal=goal.copy();self.docking_standoff=distance
        if self.stage3_tracker is False:
            result=super().finish_practical(target,t)
            result['stage3_control']=dict(mode=self.stage3_mode,fallback='original_stage3_no_checked_route',reference=self.stage3_reference)
            return result
        if t-self.stage3_started>15.:
            return self.output([0.,0.],'stage3_time_budget_exceeded',{},failure='stage3_timeout')
        command,info=self.stage3_tracker.command(self._pose,self.safety_velocity,t,RecoveryChecker(self._grid))
        if info.get('failure'):
            result=self.output([0.,0.],info['failure'],{},failure=info['failure'])
        elif info.get('done'):
            self.practical_phase='align';self.station_phase='align'
            self.practical_stop_started=t
            result=super().finish_practical(target,t)
        else:
            # Remain inside stage 3 while the checked positional route runs.
            self.practical_phase='align';self.station_phase='align'
            result=self.output(command,'stage3_'+self.stage3_mode+'_tracking',{})
        result['stage3_control']=dict(mode=self.stage3_mode,reference=self.stage3_reference,**info)
        return result
