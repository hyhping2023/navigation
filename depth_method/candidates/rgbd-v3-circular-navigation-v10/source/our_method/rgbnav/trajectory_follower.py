"""Forward SE2 arc tracking with curvature feedforward and endpoint braking."""
import math
import numpy as np
from .curvature_map import advance
from .forward_controller import distance_to_stop
from .waypoint_navigator import wrap


class TrajectoryFollower:
    def __init__(self,config):self.config=config;self.reset()

    def reset(self):
        self.cursor=0;self.last_command=np.zeros(2);self.preview=np.empty((0,3));self.info={}

    def turn(self,error,velocity):
        if abs(velocity[0])>.005:return np.zeros(2)
        p=self.config['practical_motion'];acc=self.config['execution']['angular_acceleration_rad_s2']
        dt=1./self.config['execution']['observation_hz'];remaining=max(0.,abs(error)-.025)
        speed=min(p['turn_speed_rad_s'],math.sqrt((acc*dt)**2+2*acc*remaining)-acc*dt)
        return np.array([0.,math.copysign(speed,error)]) if abs(error)>.04 else np.zeros(2)

    def command(self,pose,path,velocity,*,parking=True):
        path=np.asarray(path,float).reshape(-1,3);pose=np.asarray(pose,float)
        for _ in range(len(path)+1):
            if self.cursor>=len(path)-1:
                self.info=dict(reason='trajectory_complete',route_cursor=self.cursor)
                return np.zeros(2),self.info
            a,b=path[self.cursor:self.cursor+2];delta=b[:2]-a[:2];angle=wrap(b[2]-a[2])
            if np.linalg.norm(delta)<1e-8:
                error=wrap(b[2]-pose[2])
                if abs(error)<=.04 and np.max(abs(velocity))<=.02:
                    self.cursor+=1;continue
                command=self.turn(error,velocity);reason='trajectory_reserved_turn'
                self.info=dict(reason=reason,route_cursor=self.cursor,heading_error_rad=error)
                break
            direction=np.array([math.cos(a[2]+angle/2),math.sin(a[2]+angle/2)])
            length=float(delta@direction)/float(np.sinc(angle/(2*np.pi)))
            if length<=0.:
                self.info=dict(reason='nonforward_trajectory_rejected',route_cursor=self.cursor)
                return np.zeros(2),self.info
            curvature=angle/length
            if abs(curvature)<1e-8:progress=float((pose[:2]-a[:2])@direction)
            else:
                center=a[:2]+np.array([-math.sin(a[2]),math.cos(a[2])])/curvature
                initial=math.atan2(a[1]-center[1],a[0]-center[0])
                current=math.atan2(pose[1]-center[1],pose[0]-center[0])
                progress=wrap(current-initial)/curvature
            if progress>=length-.008 or np.linalg.norm(pose[:2]-b[:2])<.012:
                self.cursor+=1;continue
            progress=float(np.clip(progress,0.,length));reference=advance(a,[length,angle],progress/length)
            tangent=np.array([math.cos(reference[2]),math.sin(reference[2])])
            lateral=float(tangent[0]*(pose[1]-reference[1])-tangent[1]*(pose[0]-reference[0]))
            heading=wrap(reference[2]-pose[2])
            if abs(lateral)>.12 or abs(heading)>.65:
                self.info=dict(reason='trajectory_tracking_deviation',route_cursor=self.cursor,
                    lateral_error_m=lateral,heading_error_rad=heading)
                return np.zeros(2),self.info
            distance,stop=distance_to_stop(path,pose,self.cursor,parking=parking)
            p=self.config['practical_motion'];acc=self.config['execution']['linear_acceleration_m_s2']
            speed=p['cruise_speed_m_s']
            if stop:
                dt=1./self.config['execution']['observation_hz'];available=max(0.,distance-.008)
                speed=min(speed,math.sqrt((acc*dt)**2+2*acc*available)-acc*dt)
            if self.cursor+2<len(path):
                following=path[self.cursor+2];next_angle=wrap(following[2]-b[2])
                next_chord=following[:2]-b[:2]
                if np.linalg.norm(next_chord)>1e-8:
                    next_direction=np.array([math.cos(b[2]+next_angle/2),math.sin(b[2]+next_angle/2)])
                    next_length=float(next_chord@next_direction)/float(np.sinc(next_angle/(2*np.pi)))
                    next_curvature=next_angle/max(next_length,1e-8)
                    change=abs(next_curvature-curvature)
                    if change>.5:
                        entry=min(.18,.15/max(1.,change))
                        reaction=acc/self.config['execution']['observation_hz']
                        speed=min(speed,math.sqrt(reaction**2+entry**2+2*acc*(length-progress))-reaction)
            speed*=max(.3,math.cos(heading))
            if abs(curvature)>1e-8:speed=min(speed,.6/abs(curvature))
            rate=float(np.clip(curvature*speed+2.5*heading-4.*speed*lateral,-.75,.75))
            command=np.array([speed,rate]);self.info=dict(reason='continuous_arc_tracking',route_cursor=self.cursor,
                edge_curvature_m_inv=curvature,lateral_error_m=lateral,heading_error_rad=heading,
                remaining_edge_m=length-progress,distance_to_next_stop_m=distance)
            break
        self.preview=np.array([advance(pose,command,t) for t in np.linspace(0.,.3,7)])
        return command,self.info
