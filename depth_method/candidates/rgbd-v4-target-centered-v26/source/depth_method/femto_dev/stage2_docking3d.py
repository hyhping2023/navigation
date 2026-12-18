"""Source-anchored finite surfaces and multiple independently checked docking poses."""
from copy import deepcopy
import math
import numpy as np
from .stage2_targets import FiniteSurfaceTracker
from .stage2_slam import relative, move_points
from .stage2_support_geometry import CurrentSupportGeometry


class AnchoredSurfaceTracker(FiniteSurfaceTracker):
    def __init__(self, config, category, adapter, slam):
        super().__init__(config, category, adapter)
        self.slam = slam
        self.source_anchor = None
        self.source_pose = None
        self.source_fix = None
        self.selected_parameters = None
        self.precision_reference = None
        self.current_support=CurrentSupportGeometry(config,adapter,slam)

    def update_native(self, frame, pose, detections):
        old_sequence = None if self.fix is None else self.fix['sequence']
        super().update_native(frame,pose,detections)
        if self.current_support.extent is not None:
            refined=self.config['development']['stage2_navigation'].get('depth_v2',{}).get('staged_approach',{}).get('refined_target_approach',{})
            associate=(self.current_support.association_geometry if refined.get('enabled',False) else
                       self.current_support.planning_geometry)
            self.current_support.extent.observe(frame,pose,self.fix,self.category,self.complete_anchor,detections,
                associate(self.fix) if self.fix is not None else None,
                self.current_support.budget)
        if self.fix is not None and self.fix['sequence'] != old_sequence:
            if self.fix.get('geometry_reused',False) and self.source_fix is not None:
                # Current partial semantic confirmation may be fresh while its
                # geometry still belongs to the earlier complete measurement.
                # Keep that source anchor through future graph corrections.
                for name in ['sequence','time_s','score','mask_center','cropped','surface_hypothesis_count','geometry_reused',
                             'identity_only_current_depth','identity_current_depth','identity_evidence','known_sink_pair_source']:
                    if name in self.fix:self.source_fix[name]=deepcopy(self.fix[name])
                return
            self.source_anchor = self.slam.anchor_id
            self.source_pose = np.asarray(pose).copy()
            self.source_fix = deepcopy(self.fix)
            # Store finite endpoints, since their tangent scalars change under
            # translation and rotation during graph correction.
            n = self.fix['normal']
            tangent = np.array([-n[1],n[0]])
            low,high = self.fix['finite_edge_tangent_interval_m']
            surface = self.fix['surface']
            self.source_endpoints = np.array([
                [*(surface[:2]+tangent*(s-surface[:2]@tangent)),surface[2]] for s in [low,high]])

    def reanchor(self):
        if self.source_fix is None:
            return
        corrected = self.slam.source_pose(self.source_anchor,self.source_pose)
        delta = relative(self.source_pose,corrected)
        # relative() is expressed in the source base; map coordinates need the
        # global correction corrected_from_source instead.
        from .stage2_slam import compose, inverse
        delta = compose(corrected,inverse(self.source_pose))
        fix = deepcopy(self.source_fix)
        for name in ['center','surface']:
            fix[name] = move_points(fix[name][None,:],delta)[0]
        c,s = math.cos(delta[2]),math.sin(delta[2])
        fix['normal'] = np.array([[c,-s],[s,c]])@fix['normal']
        endpoints = move_points(self.source_endpoints,delta)
        tangent = np.array([-fix['normal'][1],fix['normal'][0]])
        fix['finite_edge_tangent_interval_m'] = sorted((endpoints[:,:2]@tangent).tolist())
        # Original semantic time/sequence/confirmation frames are preserved.
        self.fix = fix

    def candidate_pose(self, standoff, tangent_offset):
        measured=self.current_support.planning_geometry(self.fix)
        n = self.fix['normal'] if measured is None else measured['normal']
        surface=self.fix['surface'] if measured is None else measured['surface']
        tangent = np.array([-n[1],n[0]])
        front = max(b['center'][0]+b['size'][0]/2
                    for b in self.config['robot']['collision_boxes_base'])
        xy = surface[:2]+n*(front+standoff)+tangent*tangent_offset
        return np.array([*xy,math.atan2(-n[1],-n[0])])

    def candidate_pose_evidence(self, standoff, tangent_offset):
        """Return the selected geometry and its actual original components.

        A fresh semantic confirmation cannot relabel a retained support plane
        or retained target centre as newly measured geometry.
        """
        if self.fix is None:return None
        fix=self.fix;measured=self.current_support.planning_geometry(fix)
        raw=dict(kind='complete_target_geometry',time_s=fix.get('geometry_source_time_s',fix['time_s']),
                 sequence=fix.get('geometry_source_sequence',fix['sequence']))
        if measured is None:
            surface,normal=fix['surface'],fix['normal'];components=[raw]
        else:
            surface,normal=measured['surface'],measured['normal']
            extent=measured.get('target_extent')
            components=[dict(kind='associated_support_plane',time_s=measured['time_s'],sequence=measured['sequence']),
                        raw if extent is None else dict(kind='observed_target_extent',time_s=extent['time_s'],sequence=extent['sequence'])]
        surface,normal=np.asarray(surface),np.asarray(normal)
        front=max(b['center'][0]+b['size'][0]/2 for b in self.config['robot']['collision_boxes_base'])
        tangent=np.array([-normal[1],normal[0]])
        xy=surface[:2]+normal*(front+standoff)+tangent*tangent_offset
        oldest=min(components,key=lambda s:s['time_s'])
        return dict(goal=np.array([*xy,math.atan2(-normal[1],-normal[0])]),
                    time_s=oldest['time_s'],sequence=oldest['sequence'],components=components)

    def goal(self):
        if self.fix is None:
            return None
        if self.precision_reference is not None:
            committed=self.precision_reference.goal(self.slam)
            if committed is not None:return committed
        parameters = self.selected_parameters or (
            self.config['development']['station_standoff_from_measured_surface_m'][self.category],0.)
        return self.candidate_pose(*parameters)


class DockingCandidates:
    def __init__(self, config):
        self.settings = config['development']['stage2_navigation']['docking']
        self.last = []

    @staticmethod
    def departure_turn(checker,goal,settings):
        """Current-map proposal only; later motion still needs a live lease.

        The midpoint is part of every quarter-turn, so rejecting it can safely
        skip the longer sweep. No free cell or observation is manufactured.
        """
        for sign in (-1,1):
            middle=np.asarray(goal).copy();middle[2]+=sign*settings['angle_rad']/2
            if not checker.assess(middle)['valid']:continue
            duration=settings['angle_rad']/settings['rate_rad_s']
            if checker.motion(goal,np.array([0.,sign*settings['rate_rad_s']]),duration):return sign
        return None

    def assess(self, tracker, checker, pose):
        self.last = []
        reference=getattr(tracker,'precision_reference',None)
        if reference is not None:
            from rgbd_v2.terminal_pose_choice import choose_terminal_pose
            if reference.terminal_choice_pending:
                selected=choose_terminal_pose(tracker,checker,pose,reference,tracker.goal())
                if selected is not None:
                    self.last=[selected[0]];return selected
                return dict(status='pending_terminal_pose_evidence',source_sequence=int(tracker.fix['sequence'])),tracker.goal()
            committed=reference.assess(tracker,checker)
            if committed is not None:
                selected=choose_terminal_pose(tracker,checker,pose,reference,committed[1])
                if selected is not None:
                    reference.invalidate('forward_terminal_pose_choice_fresh_hold')
                    reference.terminal_choice_pending=True;self.last=[selected[0]];return selected
                self.last=[committed[0]]
                return committed
        if tracker.fix is None or not tracker.fix.get('finite_surface_validated',False):
            return dict(status='unobserved',source_sequence=None),None
        observer=getattr(tracker,'current_support',None)
        support=None if observer is None else observer.planning_geometry(tracker.fix)
        n = tracker.fix['normal'] if support is None else support['normal']
        tangent = np.array([-n[1],n[0]])
        low,high = tracker.fix['finite_edge_tangent_interval_m']
        surface=tracker.fix['surface'] if support is None else support['surface']
        if support is not None:
            old_tangent=np.array([-tracker.fix['normal'][1],tracker.fix['normal'][0]])
            old_surface=np.asarray(tracker.fix['surface'])
            endpoints=np.asarray([old_surface[:2]+old_tangent*(v-old_surface[:2]@old_tangent) for v in [low,high]])
            low,high=sorted((endpoints@tangent).tolist())
        departure=getattr(tracker,'departure_turn_settings',None)
        distances=self.settings['standoffs_m'] if departure is None else departure['standoffs_m']
        pairs=([(d,o) for d in distances for o in self.settings['tangent_offsets_m']] if departure is None else
               [(d,o) for o in sorted(self.settings['tangent_offsets_m'],key=abs) for d in distances])
        for standoff,offset in pairs:
            minimum=getattr(tracker,'minimum_standoff_m',None)
            if minimum is not None and standoff<minimum-1e-8:continue
            limit=self.settings['maximum_candidates'] if departure is None else min(
                self.settings['maximum_candidates'],departure['maximum_candidates'])
            if len(self.last) >= limit:
                break
            surface_along = surface[:2]@tangent+offset
            if not low <= surface_along <= high:
                continue
            goal = tracker.candidate_pose(standoff,offset)
            report = checker.assess(goal,refine=np.linalg.norm(goal[:2]-pose[:2]) <= .35)
            status = ('certified_endpoint' if report['valid'] else
                      'rejected_obstacle' if len(report['occupied_xyz']) else
                      'rejected_map_boundary' if report['reason']=='map_boundary' else 'pending_depth_evidence')
            turn=None
            if departure is not None and report['valid']:
                turn=self.departure_turn(checker,goal,departure)
                if turn is None:status='pending_departure_turn_space'
            item=dict(status=status,goal_se2=goal.tolist(),standoff_m=standoff,
                tangent_offset_m=offset,source_sequence=max(int(tracker.fix['sequence']),-1 if support is None else int(support['sequence'])),
                source_time_s=max(float(tracker.fix['time_s']),-math.inf if support is None else float(support['time_s'])),
                semantic_source_sequence=int(tracker.fix['sequence']),
                current_support_used=support is not None,
                support_source_sequence=None if support is None else int(support['sequence']),
                support_source_time_s=None if support is None else float(support['time_s']),
                map_revision=checker.grid.revision,
                occupied_voxels=len(report['occupied_xyz']),route_certified=False,
                missing_volume=checker.diagnostic(report))
            if departure is not None:
                item.update(body_endpoint_clear=bool(report['valid']),departure_turn_direction=turn,
                    departure_turn_angle_rad=departure['angle_rad'],departure_turn_map_revision=checker.grid.revision,
                    departure_motion_authorized=False)
                if report['valid'] and turn is None:item['departure_turn_failure']=checker.diagnostic()
            self.last.append(item)
            # The adaptive order prefers the semantic centre, then the
            # nearest standoff. The first certified choice is optimal in
            # that order; avoid further swept-volume queries this frame.
            if departure is not None and status=='certified_endpoint':break
        if not self.last:
            return dict(status='rejected_surface_geometry',source_sequence=int(tracker.fix['sequence'])),None
        def score(candidate):
            order = {'certified_endpoint':0,'pending_departure_turn_space':1,
                'pending_depth_evidence':2,'rejected_obstacle':3,'rejected_map_boundary':4}
            if departure is not None:
                return (order[candidate['status']],abs(candidate['tangent_offset_m']),candidate['standoff_m'])
            return (order[candidate['status']],abs(candidate['tangent_offset_m'])+
                    .3*abs(candidate['standoff_m']-.12)+
                    .02*np.linalg.norm(np.asarray(candidate['goal_se2'])[:2]-pose[:2]))
        chosen = min(self.last,key=score)
        if self.settings.get('retain_connected_parameters',False) and getattr(tracker,'selected_parameters',None) is not None:
            retained=next((c for c in self.last if (c['standoff_m'],c['tangent_offset_m'])==tracker.selected_parameters),None)
            if retained is not None and retained['status']==chosen['status'] and chosen['status']!='certified_endpoint':
                chosen=retained
        tracker.selected_parameters = (chosen['standoff_m'],chosen['tangent_offset_m'])
        if reference is not None:
            selected=choose_terminal_pose(tracker,checker,pose,reference,np.asarray(chosen['goal_se2']))
            if selected is not None:
                reference.invalidate('forward_terminal_pose_choice_fresh_hold')
                reference.terminal_choice_pending=True;self.last=[selected[0]];return selected
        return chosen,np.asarray(chosen['goal_se2'])

    def select_connected(self,tracker,checker,pose,planner,assessment,goal):
        """Joint endpoint/connection choice, preserving uncertified statuses."""
        if goal is None:return assessment,goal,[]
        records=[];choices=[]
        ordered=sorted(self.last,key=lambda c:(c['status']!='certified_endpoint',
            abs(c['tangent_offset_m'])+.3*abs(c['standoff_m']-.12)))
        for candidate in ordered:
            if candidate['status'] not in ('certified_endpoint','pending_depth_evidence'):continue
            endpoint=candidate['status']=='certified_endpoint'
            priority=(0 if endpoint else 1,
                abs(candidate['tangent_offset_m'])+.3*abs(candidate['standoff_m']-.12))
            if (self.settings.get('stop_after_provably_best_connection',False) and choices and
                    min(item[:2] for item in choices)<priority):
                # Candidates are ordered by these same first two choice keys.
                # A worse key cannot beat a complete connection already found.
                # Equal keys still need the original command-count tie break.
                break
            target=np.asarray(candidate['goal_se2']).copy()
            if not endpoint:
                observer=getattr(tracker,'current_support',None)
                measured=None if observer is None else observer.planning_geometry(tracker.fix)
                normal=tracker.fix['normal'] if measured is None else measured['normal']
                target[:2]+=normal*self.settings['observation_standoff_extra_m']
            route=planner.route(checker,pose,target,require_yaw=endpoint)
            records.append(dict(parameters=[candidate['standoff_m'],candidate['tangent_offset_m']],
                planning_goal=target.tolist(),planning_role='docking_connector' if endpoint else 'observation_approach',
                complete=route['complete'],progress_m=route['progress_m'],map_revision=route['map_revision'],
                exit_reason=route.get('exit_reason')))
            if route['complete']:choices.append((0 if endpoint else 1,
                abs(candidate['tangent_offset_m'])+.3*abs(candidate['standoff_m']-.12),
                len(route['commands']),candidate))
            if len(records)>=self.settings.get('maximum_joint_route_queries',3):break
        if choices:
            chosen=min(choices,key=lambda item:item[:3])[3]
            tracker.selected_parameters=(chosen['standoff_m'],chosen['tangent_offset_m'])
            # Endpoint status is unchanged; an observation approach route is
            # never advertised as certification of the docking connector.
            return chosen,np.asarray(chosen['goal_se2']),records
        return assessment,goal,records
