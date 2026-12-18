"""Forward route pursuit; terminal object yaw is handled after position arrival.

This controller proposes controls only. V71Navigator validates the reachable
acceleration prefix and complete braking tail against the live laser map.
"""
import math
import numpy as np
from .curvature_map import advance
from .waypoint_navigator import wrap


def distance_to_stop(path,pose,cursor,*,parking):
    path=np.asarray(path,float).reshape(-1,3);distance=0.
    for index in range(cursor,len(path)-1):
        a,b=path[index:index+2];length=float(np.linalg.norm(b[:2]-a[:2]))
        if length<1e-6:return distance,True
        distance+=float(np.linalg.norm(b[:2]-pose[:2])) if index==cursor else length
    return distance,bool(parking)


class ForwardRouteController:
    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.last_command = np.zeros(2)
        self.preview = np.empty((0, 3))
        self.cursor = 0
        self.info = {}

    def command(self, grid, pose, path, goal=None, *, parking=False, terminal_stop=False):
        path = np.asarray(path, float).reshape(-1, 3)
        pose = np.asarray(pose, float)
        p = self.config['forward_navigation']
        if not len(path):
            return np.zeros(2), dict(reason='no_forward_route')
        self.cursor = min(self.cursor, len(path)-1)
        turn = None
        while self.cursor < len(path)-1:
            a, b = path[self.cursor:self.cursor+2]
            segment = b[:2]-a[:2]
            if np.linalg.norm(segment) < 1e-6:
                error = wrap(b[2]-pose[2])
                if np.linalg.norm(pose[:2]-a[:2]) > .14:
                    return np.zeros(2), dict(reason='forward_route_position_deviation')
                if abs(error) > p['turn_tolerance_rad']:
                    turn = error
                    break
                self.cursor += 1
                continue
            projection = float((pose[:2]-a[:2])@segment/(segment@segment))
            tolerance = p['parking_position_tolerance_m'] if parking else .025
            if projection >= .98 or np.linalg.norm(pose[:2]-b[:2]) < tolerance:
                if self.cursor < len(path)-2:
                    self.cursor += 1
                    continue
                self.cursor = len(path)-1
            break
        if self.cursor >= len(path)-1:
            self.preview = pose[None, :].copy()
            self.info = dict(reason='forward_route_complete', route_cursor=self.cursor,
                forward_only_route=True, terminal_yaw_during_translation=False)
            return np.zeros(2), self.info
        remaining = float(np.linalg.norm(path[-1, :2]-pose[:2]))
        if turn is not None:
            command = np.array([0., self.turn_speed(turn)])
            reason = 'forward_route_rotate_before_driving'
            look = path[self.cursor+1, :2]
        else:
            # Follow the polyline up to the next explicit turn; never aim
            # through a corner directly at a nearby terminal point.
            a = path[self.cursor, :2]
            b = path[min(self.cursor+1, len(path)-1), :2]
            segment = b-a
            fraction = np.clip((pose[:2]-a)@segment/max(segment@segment, 1e-9), 0., 1.)
            previous = a+fraction*segment
            budget = p['lookahead_m']
            look = path[-1, :2]
            for k in range(self.cursor+1, len(path)):
                endpoint = path[k, :2]
                length = float(np.linalg.norm(endpoint-previous))
                if length < 1e-6:
                    look = endpoint
                    break
                if length >= budget:
                    look = previous+(endpoint-previous)*budget/length
                    break
                budget -= length
                look = endpoint
                previous = endpoint
            delta = look-pose[:2]
            angle = wrap(math.atan2(delta[1], delta[0])-pose[2])
            if abs(angle) > p['drive_heading_gate_rad']:
                command = np.array([0., self.turn_speed(angle)])
                reason = 'forward_face_route'
            elif parking and remaining <= p['parking_position_tolerance_m']:
                command = np.zeros(2)
                reason = 'forward_parking_position_reached'
            else:
                speed = self.config['execution']['linear_speed_m_s']
                if parking:
                    # No signed longitudinal servo and no backwards docking.
                    speed = min(speed, math.sqrt(2*self.config['execution']['linear_acceleration_m_s2']
                        *max(0., remaining-p['parking_position_tolerance_m'])))
                    speed = min(speed, max(.045, 1.8*remaining))
                speed *= max(.4, math.cos(angle))
                curvature = 2*math.sin(angle)/max(float(np.linalg.norm(delta)), .18)
                if abs(curvature) > 1e-8:
                    speed = min(speed, p['moving_angular_limit_rad_s']/abs(curvature))
                command = np.array([speed, speed*curvature])
                reason = 'forward_route_cruise' if not parking else 'forward_parking_approach'
        braking={}
        if command[0]>0. and self.config.get('continuous_docking',{}).get('endpoint_braking'):
            stop_distance,stop=distance_to_stop(path,pose,self.cursor,parking=parking)
            stop=stop or terminal_stop
            if stop:
                acceleration=self.config['execution']['linear_acceleration_m_s2']
                interval=1./self.config['execution']['observation_hz']
                available=max(0.,stop_distance-(.010 if parking else .015))
                limit=max(0.,math.sqrt((acceleration*interval)**2+2*acceleration*available)-acceleration*interval)
                command=command*min(1.,limit/command[0])
                braking=dict(endpoint_braking_regulated=True,distance_to_next_stop_m=stop_distance,
                    endpoint_speed_cap_m_s=limit,command_reaction_interval_s=interval)
        self.preview = np.array([advance(pose, command, t) for t in np.linspace(0., .9, 10)])
        self.info = dict(reason=reason, lookahead_xy=np.asarray(look).tolist(),
            route_cursor=self.cursor, speed_limit_m_s=self.config['execution']['linear_speed_m_s'],
            forward_only_route=True, terminal_yaw_during_translation=False,**braking)
        return command, self.info

    def turn_speed(self, error):
        p = self.config['forward_navigation']
        alpha = self.config['execution']['angular_acceleration_rad_s2']
        return math.copysign(min(p['turn_speed_rad_s'],
            math.sqrt(2*alpha*max(0., abs(error)-.012))), error)
