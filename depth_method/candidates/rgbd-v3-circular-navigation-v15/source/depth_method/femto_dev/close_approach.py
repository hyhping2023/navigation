"""Closer measured-surface docking; no extension of the cleared-start prior."""
import math
from copy import deepcopy
import numpy as np
from .three_stage import ThreeStagePolicy,load_three_stage
from rgbdnav.planning import wrap,advance,sweep
from rgbnav.motion_lease import leased_motion_safe


def load_close():
    c=deepcopy(load_three_stage())
    c['development']['station_standoff_from_measured_surface_m']['board']=.12
    c['development']['close_approach']={'requested_by_user':True,'front_standoff_m':.12,
        'longitudinal_tolerance_m':.025,'lateral_tolerance_m':.08,'yaw_tolerance_rad':.10,
        'precision_speed_m_s':.03,'approach_handover_m':.10,'peek_offset_m':.30,
        'peek_view_offsets_rad':[.8,-.8],'peek_hold_s':1.,'prior_radius_unchanged_m':.5}
    return c


class CloseApproachPolicy(ThreeStagePolicy):
    def __init__(self,c,category,detector=None,peek_side=0):
        super().__init__(c,category,detector);self.close=c['development']['close_approach']
        self.peek_side=peek_side;self.close_peek=None;self.close_peek_done=peek_side==0
        self.peek_pose_candidates=[]

    def step_native(self,frame,applied_vw=(0.,0.)):
        result=super().step_native(frame,applied_vw)
        result.update(goal_profile='closer_board_v1',desired_front_standoff_m=self.close['front_standoff_m'],peek_side=self.peek_side,peek_pose_candidates=self.peek_pose_candidates)
        if self.target.fix is not None:
            q=np.asarray(result['estimated_pose_se2']);fix=self.target.fix;n=fix['normal']
            c,s=math.cos(q[2]),math.sin(q[2]);rot=np.array([[c,-s],[s,c]])
            corners=[]
            for b in self.checker.boxes:
                corners.extend((np.asarray(b['center'])[:2]+np.array([[-1,-1],[-1,1],[1,-1],[1,1]])*np.asarray(b['size'])[:2]/2)@rot.T+q[:2])
            result['estimated_nearest_body_gap_m']=float(np.min((np.asarray(corners)-fix['surface'][:2])@n))
        return result

    def _gate_actions(self,pose,goal,speed,rate):
        candidates=[]
        for v,w in [(speed,rate),(speed,0),(speed*.5,rate),(min(speed,.015),rate),(0,rate)]:
            command=np.array([v,w])
            if not np.any(command):continue
            if not sweep(self.checker,pose,command,.4):continue
            if not leased_motion_safe(self.checker,pose,getattr(self,'current_applied',np.zeros(2)),command):continue
            q=advance(pose,command,.4);distance=np.linalg.norm(goal[:2]-q[:2])
            bearing=math.atan2(goal[1]-pose[1],goal[0]-pose[0]) if distance>.04 else goal[2]
            candidates.append((distance+.10*abs(wrap(bearing-q[2])),command))
        return min(candidates,key=lambda v:v[0])[1] if candidates else None

    def _goto(self,pose,goal,speed_limit=.12,position_only=False):
        distance=np.linalg.norm(goal[:2]-pose[:2]);bearing=math.atan2(goal[1]-pose[1],goal[0]-pose[0])
        desired=bearing if distance>.02 else (pose[2] if position_only else goal[2])
        error=wrap(desired-pose[2]);rate=0 if abs(error)<.015 else float(np.clip(error*1.5,-.3,.3))
        speed=0 if distance<.015 or abs(error)>.35 else min(speed_limit,float(distance)*.7)
        return self._gate_actions(pose,goal,speed,rate)

    def _peek(self,frame,pose,stopped):
        state=self.close_peek
        if frame.time_s-state['started_s']>60:
            self.status='close_peek_confirmed_goal_expired';return np.zeros(2)
        if state['mode']=='move':
            if np.linalg.norm(pose[:2]-state['waypoint'][:2])<.025:
                self.status='close_peek_brake'
                if stopped:state.update(mode='view',index=0,until=None)
                return np.zeros(2)
            command=self._goto(pose,state['waypoint'],.05,True)
            self.status='close_peek_move' if command is not None else 'close_peek_route_not_certified'
            return np.zeros(2) if command is None else command
        if state['mode']=='reacquire':
            error=wrap(state['confirmed_goal'][2]-pose[2])
            if abs(error)>.03:
                command=np.array([0.,np.clip(error*1.5,-.25,.25)])
                self.status='close_peek_return_to_confirmed_target'
                if sweep(self.checker,pose,command,.4) and leased_motion_safe(self.checker,pose,getattr(self,'current_applied',np.zeros(2)),command):return command
                self.status='close_peek_return_turn_not_certified';return np.zeros(2)
            self.status='close_peek_stopped_target_reacquisition'
            if stopped and self.target.complete_anchor and self.target.confirmed(frame.time_s):
                self.close_peek_done=True;self.close_peek=None;self.status='close_peek_completed'
            return np.zeros(2)
        if state['index']>=len(self.close['peek_view_offsets_rad']):
            state['mode']='reacquire';self.status='close_peek_begin_target_reacquisition';return np.zeros(2)
        goal=state['confirmed_goal'];bearing=math.atan2(goal[1]-pose[1],goal[0]-pose[0])
        desired=wrap(bearing+self.close['peek_view_offsets_rad'][state['index']]);error=wrap(desired-pose[2])
        if abs(error)>.03:
            command=np.array([0.,np.clip(error*1.5,-.25,.25)])
            self.status='close_peek_observation_turn'
            if sweep(self.checker,pose,command,.4) and leased_motion_safe(self.checker,pose,getattr(self,'current_applied',np.zeros(2)),command):return command
            self.status='close_peek_turn_not_certified';return np.zeros(2)
        self.status='close_peek_stopped_depth_observation'
        if stopped and state['until'] is None:state['until']=frame.time_s+self.close['peek_hold_s']
        if state['until'] is not None and frame.time_s>=state['until']:state['index']+=1;state['until']=None
        return np.zeros(2)

    def _travel(self,frame,pose,stopped):
        if self.close_peek is not None:return self._peek(frame,pose,stopped)
        remembered=self.target.complete_anchor and self.target.fix is not None and frame.time_s-self.target.fix['time_s']<60
        if not remembered:return super()._travel(frame,pose,stopped)
        if not self.close_peek_done:
            yaw=self.target.goal()[2];side=self.peek_side*np.array([-math.sin(yaw),math.cos(yaw)])
            waypoint=self.certified_peek_waypoint(pose,side)
            if waypoint is None:self.status='no_certified_close_peek_pose';return np.zeros(2)
            self.close_peek={'mode':'move','waypoint':waypoint,'confirmed_goal':self.target.goal().copy(),'started_s':frame.time_s};return self._peek(frame,pose,stopped)
        goal=self.target.goal()
        if np.linalg.norm(pose[:2]-goal[:2])<=self.close['approach_handover_m']:
            self.status='close_approach_brake'
            if stopped:self.stage=3;self.status='close_precision_handover'
            return np.zeros(2)
        command=self._goto(pose,goal)
        self.status='closer_measured_station_approach' if command is not None else 'closer_approach_not_certified'
        return np.zeros(2) if command is None else command

    def certified_peek_waypoint(self,pose,side):
        self.peek_pose_candidates=[]
        for distance in [self.close['peek_offset_m'],.20,.15,.10,.05]:
            xy=pose[:2]+side*distance
            poses=np.array([[*xy,angle] for angle in np.linspace(-math.pi,math.pi,181)])
            certified=all(bool(self.checker.batch_poses([q])[0]) for q in poses)
            self.peek_pose_candidates.append({'offset_m':distance,'measured_map_or_fixed_prior_full_turn_certified':certified})
            if certified:return np.array([*xy,math.atan2(side[1],side[0])])
        return None

    def _precision(self,pose,goal):
        forward=np.array([math.cos(goal[2]),math.sin(goal[2])]);left=np.array([-forward[1],forward[0]])
        delta=goal[:2]-pose[:2];longitudinal=float(delta@forward);lateral=float(delta@left)
        position_done=abs(longitudinal)<=self.close['longitudinal_tolerance_m'] and abs(lateral)<=self.close['lateral_tolerance_m']
        desired=goal[2] if position_done else goal[2]+float(np.clip(math.atan2(lateral,max(longitudinal,.12)),-.2,.2))
        error=wrap(desired-pose[2]);rate=0 if abs(error)<.015 else float(np.clip(error*1.5,-.25,.25))
        speed=0 if position_done or longitudinal<.008 or abs(error)>.30 else min(self.close['precision_speed_m_s'],longitudinal*.5)
        return self._gate_actions(pose,goal,speed,rate)

    def _align(self,frame,pose,stopped):
        if not self.target.confirmed(frame.time_s):
            self.arrival_frames=[];self.status='close_target_reobservation_required'
            if self.target.complete_anchor and self.target.fix is not None and frame.time_s-self.target.fix['time_s']<60:
                error=wrap(self.target.goal()[2]-pose[2]);command=np.array([0.,np.clip(error*1.5,-.25,.25)])
                if abs(error)>.05 and sweep(self.checker,pose,command,.4):self.status='close_target_reobservation_turn';return command
            return np.zeros(2)
        goal=self.target.goal();f=np.array([math.cos(goal[2]),math.sin(goal[2])]);left=np.array([-f[1],f[0]]);delta=goal[:2]-pose[:2]
        reached=abs(delta@f)<=self.close['longitudinal_tolerance_m'] and abs(delta@left)<=self.close['lateral_tolerance_m'] and abs(wrap(goal[2]-pose[2]))<=self.close['yaw_tolerance_rad']
        if reached:
            if stopped and self.target.fix['sequence']!=self.last_arrival_target_sequence:
                self.arrival_frames.append(frame.time_s);self.last_arrival_target_sequence=self.target.fix['sequence']
            self.status='close_arrival_stop_and_verify'
            if len(self.arrival_frames)>=2 and self.arrival_frames[-1]-self.arrival_frames[0]>=.3:self.terminal=True;self.status='arrived_rgbd_confirmed'
            return np.zeros(2)
        self.arrival_frames=[];command=self._precision(pose,goal)
        self.status='close_measured_geometry_precision' if command is not None else 'close_precision_not_certified'
        return np.zeros(2) if command is None else command
