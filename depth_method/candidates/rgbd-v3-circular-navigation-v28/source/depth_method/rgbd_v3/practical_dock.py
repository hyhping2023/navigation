"""Stop in an observed usable region before requesting trajectory recovery.

The reference is immutable. Live range and full native braking still veto a
stop/turn. The independent evaluator keeps its original strict/practical rules.
"""
from dataclasses import dataclass
import hashlib
import json
import math
import numpy as np
from rgbdnav.planning import wrap


def geometry(pose, goal, standoff, boxes):
    pose, goal = np.asarray(pose), np.asarray(goal)
    heading = np.array([math.cos(goal[2]), math.sin(goal[2])])
    front = max(b['center'][0]+b['size'][0]/2 for b in boxes)
    surface = goal[:2]+heading*(front+standoff)
    c, s = math.cos(pose[2]), math.sin(pose[2])
    rotation = np.array([[c, -s], [s, c]])
    corners = np.concatenate([
        (np.asarray(b['center'])[:2]+np.array([[-1,-1],[-1,1],[1,-1],[1,1]])*
         np.asarray(b['size'])[:2]/2)@rotation.T+pose[:2] for b in boxes])
    return dict(front_gap_m=float(np.min((surface-corners)@heading)),
        lateral_m=abs(float((pose[:2]-goal[:2])@np.array([-heading[1],heading[0]]))),
        yaw_error_rad=abs(wrap(pose[2]-goal[2])))


@dataclass
class CompletedEntryTrace:
    entry: object
    records: list
    identifier: str

    @property
    def target_sequence(self): return self.entry.target_sequence

    @property
    def target_time_s(self): return self.entry.target_time_s

    def current(self, slam):
        _, staging = self.entry.current(slam)
        poses = np.asarray([slam.source_pose(r['anchor'],r['pose']) for r in self.records])
        return poses, staging


class PracticalDock:
    def __init__(self, settings):
        self.p = settings
        self.reset()

    def reset(self):
        self.trajectory_id = None
        self.records = []
        self.since = None
        self.samples = {}
        self.correct_since = None
        self.corrections = 0
        self.last = {}

    def observe(self, policy, frame, pose, poses):
        if self.trajectory_id != policy.dock_plan.identifier:
            self.reset()
            self.trajectory_id = policy.dock_plan.identifier
            self.records.append(dict(anchor=policy.odometry.anchor_id,
                pose=poses[0].tolist(),time_s=frame.time_s,sequence=-1))
        if not self.records or self.records[-1]['sequence'] != frame.sequence:
            self.records.append(dict(anchor=policy.odometry.anchor_id,
                pose=np.asarray(pose).tolist(),time_s=frame.time_s,sequence=frame.sequence))

    def _inside(self, value):
        margin = self.p['position_buffer_m']
        return (self.p['front_gap_min_m']+margin <= value['front_gap_m'] <= self.p['front_gap_max_m']-margin and
                value['lateral_m'] <= self.p['lateral_max_m']-margin and
                value['yaw_error_rad'] <= self.p['yaw_max_rad']-self.p['yaw_buffer_rad'])

    def arrival(self, policy, frame, pose, stopped):
        reference = policy.approach_reference
        measured = reference._measurement(policy,frame)
        if measured is None:
            self.since=None; self.samples.clear()
            return None
        goal = reference.goal(policy,policy.selected_standoff)
        boxes = policy.config['robot']['collision_boxes_base']
        frozen = geometry(pose,goal,policy.selected_standoff,boxes)
        live = geometry(pose,measured['goal'],policy.selected_standoff,boxes)
        # The current visible midpoint has no lateral positioning authority.
        live['lateral_m'] = frozen['lateral_m']
        inside = self._inside(frozen) and self._inside(live)
        self.last.update(profile='practical_docking_v1', frozen=frozen, live=live,
            inside=inside,reference_id=reference.plan.identifier,
            geometry_time_s=reference.plan.target_time_s,
            live_range_time_s=measured['stamp'],live_range_sequence=measured['sequence'])
        if not inside:
            self.since=None; self.samples.clear()
            return None
        # Braking from the actual applied velocity and the stopped body both
        # require the same native certificate as all other commands.
        if not policy._gate(pose,np.zeros(2)):
            self.since=None; self.samples.clear()
            policy.status='v3_practical_arrival_braking_not_clear'
            self.last.update(state='brake_veto',native_brake_certified=False)
            return np.zeros(2)
        self.last['native_brake_certified']=True
        if not stopped:
            self.since=None; self.samples.clear()
            policy.status='v3_practical_arrival_braking'
            self.last['state']='braking'
            return np.zeros(2)
        if self.since is None: self.since=frame.time_s
        # A repeated semantic label cannot manufacture new depth confirmation.
        if measured['stamp'] >= self.since-1e-8:
            self.samples[measured['sequence']]=measured['stamp']
        self.samples={seq:t for seq,t in self.samples.items()
                      if 0 <= frame.time_s-t <= reference.p['measurement_age_s']}
        self.last.update(state='confirming',stopped_since_s=self.since,
                         confirmation_sources=[dict(sequence=s,time_s=t) for s,t in self.samples.items()])
        policy.status='v3_practical_arrival_confirming'
        if (frame.time_s-self.since >= policy.v3['stopped_confirmation_s'] and
                len(self.samples) >= policy.v3['minimum_confirmation_frames']):
            # Preserve only observed positions through the stopped endpoint.
            # Never reverse from an unvisited nominal end of the entry path.
            digest=hashlib.sha256((self.trajectory_id+json.dumps(self.records,sort_keys=True)).encode()).hexdigest()
            original=policy.dock_plan
            policy.dock_plan=CompletedEntryTrace(original,[dict(r) for r in self.records],digest)
            self.last.update(state='confirmed',arrival_time_s=frame.time_s,
                actual_endpoint=np.asarray(pose).tolist(),observed_trace_points=len(self.records),
                original_trajectory_id=original.identifier,exit_trace_id=digest,
                nominal_endpoint_retained=False)
            policy.terminal=True;policy.phase='docked';policy.status='arrived_rgbd_confirmed'
        return np.zeros(2)

    def correct_heading(self, policy, frame, pose, stopped, poses):
        """Bounded zero-translation correction; .04 rad still stops translation."""
        error=wrap(float(poses[0,2])-pose[2])
        heading=np.array([math.cos(poses[0,2]),math.sin(poses[0,2])])
        lateral=abs(float((pose[:2]-poses[0,:2])@np.array([-heading[1],heading[0]])))
        eligible=(abs(error)<=self.p['local_correction_max_yaw_rad'] and
                  lateral<=policy.v3['entry_tracking_margin_m'])
        if not eligible: return None
        if self.correct_since is None:
            if self.corrections>=self.p['maximum_local_corrections']: return None
            self.correct_since=frame.time_s; self.corrections+=1
        if frame.time_s-self.correct_since>self.p['local_correction_max_s']: return None
        self.last.update(state='local_heading_correction',correction_count=self.corrections,
                         correction_heading_error_rad=float(error),correction_since_s=self.correct_since)
        if abs(error)<=self.p['local_correction_resume_yaw_rad']:
            self.correct_since=None
            return None
        command=np.array([0.,float(np.clip(1.5*error,-.08,.08))])
        # First brake translation, then use the inherited measured-pivot guard.
        if abs(policy.current_applied[0])>.001 or policy._waiting_for_pivot_reference(command):
            policy.status='v3_entry_local_correction_braking'
            return np.zeros(2)
        policy.status='v3_entry_local_heading_correction'
        if not policy._gate(pose,command):
            policy.status='v3_entry_local_correction_not_clear'
            return np.zeros(2)
        return command
