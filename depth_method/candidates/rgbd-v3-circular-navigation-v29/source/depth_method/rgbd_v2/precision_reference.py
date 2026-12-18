"""A measured docking reference is stable; only live sweeps authorize motion."""
from copy import deepcopy
import math
import numpy as np
from rgbdnav.planning import wrap
from femto_dev.stage2_slam import compose,inverse,move_points


class QualifiedGoalReference:
    def __init__(self,settings):
        self.settings=settings;self.reference=None;self.active=False
        self.invalidated=False;self.ever_qualified=False;self.commits=0;self.last={}
        self.terminal_choice_pending=False;self.terminal_selections=0
        self.terminal_choice_trigger=None

    def invalidate(self,reason):
        self.active=False;self.invalidated=True
        self.last=dict(status=reason,active=False,motion_authority=False,writes_free_map=False)

    def _delta(self,slam):
        r=self.reference
        return compose(slam.source_pose(r['anchor_id'],r['source_pose']),inverse(r['source_pose']))

    def _point(self,slam,name):
        return move_points(np.asarray(self.reference[name])[None,:],self._delta(slam))[0]

    def goal(self,slam):
        if not self.active:return None
        delta=self._delta(slam);goal=self.reference['goal'].copy()
        goal[:2]=move_points(np.array([[*goal[:2],0.]]),delta)[0,:2]
        goal[2]=wrap(goal[2]+delta[2]);return goal

    def outer_correspondence_context(self,slam,now,pose_budget):
        if not self.active:return None
        r=self.reference;p=self.settings
        ages=[now-r[k] for k in ['outer_time_s','extent_time_s']]
        if (not all(0<=age<=p['maximum_original_age_s'] for age in ages) or
                not 0<=pose_budget-r['pose_budget']<=p['maximum_relative_pose_budget_m']):return None
        delta=self._delta(slam);c,s=math.cos(delta[2]),math.sin(delta[2])
        return dict(surface=self._point(slam,'surface'),normal=np.array([[c,-s],[s,c]])@r['normal'],
            outer_sequence=r['outer_sequence'],outer_time_s=r['outer_time_s'],
            original_age_s=max(ages),motion_authority=False,writes_free_map=False)

    def commit(self,tracker,pose,goal,assessment):
        p=self.settings;o=tracker.current_support;now=o.now
        if tracker.category not in p['categories'] or not tracker.confirmed(now):return False
        support=o.planning_geometry(tracker.fix)
        extent=None if support is None else support.get('target_extent')
        if (support is None or extent is None or support.get('consistent_observations',0)<3 or
                o.source is None or o.extent.source is None):return False
        # A first near goal must use the original fresh qualification. A new
        # endpoint may reuse that same measured geometry after a live-map veto;
        # its original age and uncertainty budget are never reset by selection.
        limit=p['maximum_original_age_s'] if self.ever_qualified else p['maximum_initial_age_s']
        ages=[now-support['time_s'],now-extent['time_s']]
        budget=min(o.source['pose_budget'],o.extent.source['pose_budget'])
        if (not all(0<=age<=limit for age in ages) or
                not 0<=o.budget-budget<=p['maximum_relative_pose_budget_m']):return False
        self.reference=dict(goal=np.asarray(goal).copy(),surface=np.asarray(support['surface']).copy(),
            normal=np.asarray(support['normal']).copy(),center=np.asarray(extent['center']).copy(),
            anchor_id=tracker.slam.anchor_id,source_pose=np.asarray(pose).copy(),pose_budget=budget,
            outer_sequence=support['sequence'],outer_time_s=support['time_s'],
            extent_sequence=extent['sequence'],extent_time_s=extent['time_s'],
            confirmation_sources=deepcopy(extent['confirmation_sources']),assessment=deepcopy(assessment))
        self.active=True;self.invalidated=False;self.ever_qualified=True;self.commits+=1
        if assessment.get('forward_terminal_pose_choice',False):self.terminal_selections+=1
        self.terminal_choice_pending=False
        tracker.precision_reference=self
        o.precision_reference=self
        self.last=dict(status='committed_measured_precision_goal',active=True,commits=self.commits,
            goal_se2=np.asarray(goal).tolist(),outer_sequence=support['sequence'],outer_time_s=support['time_s'],
            extent_sequence=extent['sequence'],extent_time_s=extent['time_s'],
            maximum_original_age_s=p['maximum_original_age_s'],pose_budget_source=budget,
            terminal_pose_selections=self.terminal_selections,
            forward_terminal_pose_choice=bool(assessment.get('forward_terminal_pose_choice',False)),
            motion_authority=False,writes_free_map=False)
        return True

    def assess(self,tracker,checker):
        if not self.active:return None
        p=self.settings;r=self.reference;o=tracker.current_support;now=o.now
        def reject(reason):self.invalidate(reason);return None
        if tracker.category not in p['categories']:return reject('precision_reference_wrong_category')
        if not all(0<=now-r[k]<=p['maximum_original_age_s'] for k in ['outer_time_s','extent_time_s']):
            return reject('precision_reference_original_source_expired')
        if not 0<=o.budget-r['pose_budget']<=p['maximum_relative_pose_budget_m']:
            return reject('precision_reference_pose_budget_expired')
        support=o.association_geometry(tracker.fix)
        if support is None:return reject('precision_reference_outer_unavailable')
        normal=np.asarray(support['normal']);delta=self._delta(tracker.slam)
        c,s=math.cos(delta[2]),math.sin(delta[2]);old_normal=np.array([[c,-s],[s,c]])@r['normal']
        if normal@old_normal<math.cos(p['maximum_normal_change_rad']):
            return reject('precision_reference_normal_changed')
        if abs(float((np.asarray(support['surface'])-self._point(tracker.slam,'surface'))[:2]@old_normal))>p['maximum_plane_shift_m']:
            return reject('precision_reference_plane_changed')
        extent=o.extent.planning_center(tracker.fix,now,o.budget,normal)
        if extent is None:return reject('precision_reference_extent_unavailable')
        tangent=np.array([-old_normal[1],old_normal[0]])
        if abs(float((np.asarray(extent['center'])-self._point(tracker.slam,'center'))[:2]@tangent))>p['maximum_center_shift_m']:
            return reject('precision_reference_center_changed')
        goal=self.goal(tracker.slam)
        current_endpoint=checker.assess(goal)
        if not current_endpoint['valid']:return reject('precision_reference_current_endpoint_blocked')
        turn=getattr(tracker,'departure_turn_settings',None);direction=None
        if turn is not None:
            from femto_dev.stage2_docking3d import DockingCandidates
            direction=DockingCandidates.departure_turn(checker,goal,turn)
            if direction is None:return reject('precision_reference_current_exit_blocked')
        assessment=deepcopy(r['assessment']);assessment.update(status='certified_endpoint',goal_se2=goal.tolist(),
            map_revision=checker.grid.revision,missing_volume=checker.diagnostic(current_endpoint),occupied_voxels=0,
            route_certified=False,precision_reference_used=True,
            reference_outer_sequence=r['outer_sequence'],reference_outer_time_s=r['outer_time_s'],
            reference_extent_sequence=r['extent_sequence'],reference_extent_time_s=r['extent_time_s'])
        if turn is not None:
            assessment.update(departure_turn_direction=direction,departure_turn_map_revision=checker.grid.revision,
                departure_motion_authorized=False)
        self.last.update(status='same_measured_precision_goal',active=True,goal_se2=goal.tolist(),
            outer_observation_age_s=now-r['outer_time_s'],extent_observation_age_s=now-r['extent_time_s'],
            current_map_revision=checker.grid.revision)
        return assessment,goal
