"""Fit visible vertical surfaces, with a stopped pair for local alignment.

Horizontal tabletop interiors cannot supply a front direction. Surface samples
use the existing depth-normal/discontinuity filter; all original depth returns
still enter the obstacle map. No semantic/scene normals or world poses are used.
"""
import math
import numpy as np
from femto_dev.navigation import depth_surface_samples
from rgbdnav.contracts import base_from_optical
from rgbdnav.planning import wrap
from .edge_reference import EdgeReference, fit_front_edges
from .target import base_points


class SurfaceEdgeReference(EdgeReference):
    def models(self, frame, pose, target, previous_normal):
        depth = self.adapter.project(frame)[0]
        points, _ = depth_surface_samples(depth, self.config['camera'],
            base_from_optical(self.config['camera']), stride=1)
        region = base_points(np.asarray(target)[None, :], pose)[0]
        return fit_front_edges(points, region, [0., 0.], self.p, previous_normal)


class StoppedEdge:
    """Commit one consistent pair per stopped window; never restamp a source."""
    def __init__(self, config, adapter, slam, reference_factory=None):
        self.config=config; self.adapter=adapter; self.slam=slam
        self.reference_factory=reference_factory
        self.p=config['development']['stage2_navigation']['operable']
        self.reset()

    def reset(self):
        self.reference=None; self.pending=None; self.last_sequence=-1
        self.last=dict(reason='local_edge_not_observed', ready=False)

    def ready(self, stamp):
        edge=None if self.reference is None else self.reference.current()
        return bool(edge is not None and edge['confirmations']>=self.p['edge_confirmation_frames']
                    and 0<=stamp-edge['time_s']<=self.p['edge_age_s'])

    def observe(self, frame, pose, target, stopped):
        if frame.sequence<=self.last_sequence:return
        self.last_sequence=frame.sequence
        if not stopped:
            self.pending=None
            self.last=dict(reason='local_edge_wait_for_stop', ready=self.ready(frame.time_s))
            return
        if self.ready(frame.time_s):return
        measured=(self.reference_factory() if self.reference_factory is not None else
                  SurfaceEdgeReference(self.config,self.adapter,self.slam))
        measured.update(frame,pose,target)
        edge=measured.current()
        if edge is None:
            self.pending=None; self.last=dict(reason='no_current_surface_edge',ready=False)
            return
        if self.pending is not None:
            old, old_pose=self.pending
            previous=old.current()
            age=frame.time_s-previous['time_s']
            same=(np.linalg.norm(np.asarray(pose)[:2]-old_pose[:2])<=.01
                  and abs(wrap(pose[2]-old_pose[2]))<=.01
                  and abs(wrap(edge['yaw']-previous['yaw']))<=self.p['edge_update_step_rad']
                  and np.linalg.norm(edge['point']-previous['point'])<=self.p['region_update_limit_m'])
            if same and 0<=age<=self.p['edge_age_s']:
                if age<self.p['independent_map_interval_s']-1e-8:return
                measured.confirmations=self.p['edge_confirmation_frames']
                self.reference=measured; self.pending=None
                self.last=dict(reason='stopped_surface_edge_pair',ready=True,
                    sequences=[previous['sequence'],frame.sequence],
                    source_time_s=frame.time_s,yaw_rad=float(edge['yaw']))
                return
        self.pending=(measured,np.asarray(pose,float).copy())
        self.last=dict(reason='waiting_for_independent_surface_edge',ready=False,
                       source_time_s=frame.time_s,sequence=frame.sequence)
