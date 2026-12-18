"""Analytic derivatives for the same 0.8 s third-stage tracking objective.

This opt-in revision removes finite-difference rollout duplication. The
reference, actuator model, constraints, deadline and original safety stay fixed.
"""
import time
import numpy as np
from scipy.optimize import minimize
from .relative_pose import wrap
from .staged_parking import StagedParkingMPC
from .stage3_control import Stage3Tracker


def rollout_jacobian(pose,previous,plan):
    """Exact derivatives of piecewise actuator ramps and SE2 integration."""
    plan=np.asarray(plan,float);n=plan.size;velocity=np.asarray(previous,float).copy()
    dv=np.zeros((2,n));q=np.asarray(pose,float).copy();dq=np.zeros((3,n));poses=[];jac=[]
    for i,requested in enumerate(plan):
        requested_jac=np.zeros((2,n));requested_jac[0,2*i]=1.;requested_jac[1,2*i+1]=1.
        delta=requested-velocity;block=[]
        for tick in [1,2,3]:
            ramp=tick*np.array([.02,.05]);inside=abs(delta)<ramp
            u=velocity+np.clip(delta,-ramp,ramp)
            du=np.where(inside[:,None],requested_jac,dv)
            block.append((u,du))
        for u,du in block:
            turn=u[1]/30;dturn=du[1]/30;middle=q[2]+turn/2
            half=turn/2
            if abs(turn)<1e-5:
                sinc=1-turn*turn/24;dsinc=-turn/12
            else:
                sinc=np.sin(half)/half;dsinc=(half*np.cos(half)-np.sin(half))/(2*half*half)
            length=u[0]/30*sinc;dlength=du[0]/30*sinc+u[0]/30*dsinc*dturn
            dmiddle=dq[2]+dturn/2
            dq[0]+=dlength*np.cos(middle)-length*np.sin(middle)*dmiddle
            dq[1]+=dlength*np.sin(middle)+length*np.cos(middle)*dmiddle
            dq[2]+=dturn
            q[0]+=length*np.cos(middle);q[1]+=length*np.sin(middle);q[2]+=turn
            poses.append(q.copy());jac.append(dq.copy())
        velocity=block[-1][0];dv=block[-1][1]
    poses=np.asarray(poses);poses[:,2]=wrap(poses[:,2])
    return poses,np.asarray(jac)


def tracking_objective(flat,pose,velocity,references,servo):
    plan=flat.reshape(-1,2);poses,jac=rollout_jacobian(pose,velocity,plan)
    error=poses[2::3]-references;error[:,2]=wrap(error[:,2]);scale=np.array([.03,.025,.06])
    cost=float(np.sum((error/scale)**2))
    gradient=np.einsum('ij,ijk->k',2*error/scale**2,jac[2::3])
    smooth=np.diff(np.vstack([velocity,plan]),axis=0);smooth_scale=np.array([.08,.4])
    cost+=.10*float(np.sum((smooth/smooth_scale)**2))
    gs=.20*smooth/smooth_scale**2
    gradient=gradient.reshape(-1,2);gradient+=gs;gradient[:-1]-=gs[1:]
    deviation=plan-servo;scale_u=np.array([.12,.7])
    cost+=.03*float(np.sum((deviation/scale_u)**2));gradient+=.06*deviation/scale_u**2
    return cost,gradient.ravel()


class AnalyticStage3Tracker(Stage3Tracker):
    def mpc(self,pose,velocity,stage,elapsed,servo,checker):
        began=time.perf_counter();horizon=8;budget=.025
        indices=np.minimum(((elapsed+np.arange(1,horizon+1)*.1)*30).astype(int),len(stage.poses)-1)
        references=stage.poses[indices]
        lower=np.tile([0.,-.7] if stage.gear>=0 else [-.12,-.7],(horizon,1)).astype(float)
        upper=np.tile([.12,.7] if stage.gear>=0 else [0.,.7],(horizon,1)).astype(float)
        if stage.kind=='turn':lower[:,0]=-.000001;upper[:,0]=.000001
        seed=np.tile(servo,(horizon,1))
        if self.previous_plan is not None:seed=np.vstack([self.previous_plan[1:],self.previous_plan[-1]])
        seed=np.clip(seed,lower,upper);best=[float('inf'),seed.copy()];evaluations=0
        class Deadline(Exception):pass
        def objective(flat):
            nonlocal evaluations
            if time.perf_counter()-began>budget:raise Deadline()
            evaluations+=1
            cost,gradient=tracking_objective(flat,pose,velocity,references,servo)
            if cost<best[0]:best[:]=[cost,flat.reshape(-1,2).copy()]
            return cost,gradient
        deadline=False
        try:
            fit=minimize(objective,seed.ravel(),jac=True,method='L-BFGS-B',bounds=list(zip(lower.ravel(),upper.ravel())),
                         options=dict(maxiter=4,maxfun=20,ftol=1e-5,maxls=8))
            candidate=fit.x.reshape(-1,2)
        except Deadline:
            deadline=True;candidate=best[1]
        solve_wall=time.perf_counter()-began
        # Also reject a solve which crossed the budget on its final evaluation.
        deadline=deadline or solve_wall>budget
        poses,_=StagedParkingMPC.rollout(pose,velocity,candidate,brake=True)
        checked=bool(checker.batch_poses(poses,require_known=True).all());accepted=checked and not deadline
        self.previous_plan=candidate if accepted else None
        command=candidate[0].copy() if accepted else servo.copy()
        if stage.kind=='turn':command[0]=0.
        return command,dict(used=bool(accepted),deadline=bool(deadline),prediction_checked=checked,
            evaluations=evaluations,solve_wall_s=solve_wall,analytic_jacobian=True,
            solve_and_check_wall_s=time.perf_counter()-began,
            fallback='current_servo_through_original_safety' if not accepted else None)
