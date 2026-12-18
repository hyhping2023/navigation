"""Bind policy, PhysX and quantized sensor clocks before any wheel command."""
import math
import numpy as np

PHYSICS_DT=1/120

def sensor_time(raw,offset,now,scale=1.):
    elapsed=(float(raw)-float(offset))*scale
    tick=round(elapsed/PHYSICS_DT);stamp=tick*PHYSICS_DT
    tolerance=min(PHYSICS_DT/4,max(1e-7,4*np.finfo(np.float32).eps*max(1.,abs(raw))))
    if (not math.isfinite(elapsed) or abs(elapsed-stamp)>tolerance or
            stamp>now+1e-7 or now-stamp>PHYSICS_DT*2+tolerance):
        raise ValueError('Raw IMU clock differs from verified physics clock')
    return stamp

def fit_sensor_clock(pairs):
    pairs=np.asarray(pairs,float)
    if pairs.shape[0]<6 or pairs.ndim!=2 or pairs.shape[1]!=2 or not np.isfinite(pairs).all():
        raise ValueError('Independent raw/physics clock pairs required')
    values=pairs-pairs[0]
    if (np.diff(values,axis=0)<=0).any():raise ValueError('Clock pairs must advance')
    scale=float(values[:,0]@values[:,1]/(values[:,0]@values[:,0]))
    residual=float(np.max(abs(values[:,1]-scale*values[:,0])))
    if not .25<=scale<=4. or residual>PHYSICS_DT/4:
        raise ValueError('Sensor clock is not a stable affine physics clock')
    return scale,residual

def assert_step(before,after):
    tolerance=min(PHYSICS_DT/10,max(1e-7,4*np.finfo(np.float32).eps*max(abs(before),abs(after),1.)))
    if abs((after-before)-PHYSICS_DT)>tolerance:
        raise RuntimeError(f'Physics step differs from registered 120 Hz clock: before={before!r}, after={after!r}, delta={after-before!r}')

def configure(stage,manager):
    from pxr import UsdPhysics,PhysxSchema
    scenes=[]
    # The manager may create an additional default /PhysicsScene. Configure
    # every actual Scene after setup, including that new default scene.
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene):
            PhysxSchema.PhysxSceneAPI.Apply(prim).CreateTimeStepsPerSecondAttr(120)
            scenes.append(str(prim.GetPath()))
    if not scenes or abs(manager.get_physics_dt()-PHYSICS_DT)>1e-9:
        raise RuntimeError('Simulation manager has no matching 120 Hz scene')
    return dict(passed=True,scene_paths=scenes,physics_dt_s=manager.get_physics_dt(),
        policy_dt_s=.1,control_dt_s=1/30,clock_scope='actual_physics_steps',
        raw_sensor_timestamp_retained=True)
