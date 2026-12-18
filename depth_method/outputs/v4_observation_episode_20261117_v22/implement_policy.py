from pathlib import Path
O=Path(__file__).resolve().parent;S=O.parents[2]/'depth_method/candidates/rgbd-v4-target-centered-v22/source/depth_method/rgbd_v4'
p=S/'view_refresh_track.py';s=p.read_text().replace("        measured_bounds=candidate.association_diagnostics\n", """        measured_bounds=candidate.association_diagnostics
        # Keep provenance from the measurement actually selected by the depth /
        # instance score, rather than an unrelated highest RGB score.
        matched=[b for _,b in options if b['complete_view'] and
                 b['bounds']==measured_bounds['bounds']]
        if matched:self.latest_observation.update(matched[0])
""");p.write_text(s)
p=S/'observation_policy.py';s=p.read_text();s=s.replace("            if command is not None:self.staging_orientation=None;return command", "            if command is not None:return command")
# Missing/currently stale evidence can be sought using a route's heading. It
# never grants arrival or stage-three handover authority.
s=s.replace("        if not self.local_edge.ready(frame.time_s):return self._local_hold(frame,pose,'v22_wait_for_associated_front')", """        if not self.local_edge.ready(frame.time_s):
            plan=resolve(self)
            if plan is not None and abs(wrap(plan['yaw']-pose[2]))>self.op['staging_yaw_rad']:
                if not stopped:self.status='v22_brake_before_observation_heading';return np.zeros(2)
                if self._select_view_turn(frame,pose,plan['yaw']):
                    self.status='v22_observation_heading_selected';return np.zeros(2)
            return self._local_hold(frame,pose,'v22_wait_for_associated_front')""",1)
a=s.index('    def _start_view_action(');b=s.index('    def _observe_current_view(',a)
s=s[:a]+'''    def _select_view_turn(self,frame,pose,yaw):
        # One bounded observation episode. Heading comes from an already
        # committed route or current RGB bearing, not a new arrival certificate.
        return self.recovery.select('view_turn',frame,
            anchor=int(self.odometry.anchor_id),origin=np.asarray(pose,float).copy(),
            relative_yaw=wrap(yaw-pose[2]))

    def _start_view_action(self,frame,pose,observation):
        if observation['sequence']<=self._view_considered_sequence:return False
        if self.recovery.attempts>=self.op['maximum_recoveries']:return False
        self._view_considered_sequence=observation['sequence']
        plan=resolve(self) if self.staging_orientation is not None else None
        yaw=plan['yaw'] if plan is not None else self.target.bearing_yaw()
        if yaw is None:return False
        both=observation['crop']['left'] and observation['crop']['right']
        if not both and abs(wrap(yaw-pose[2]))>self.op['staging_yaw_rad']:
            return self._select_view_turn(frame,pose,yaw)
        # The existing retreat remains available when turning cannot open view.
        distance=self.op['clipped_view_lateral_limit_m'];endpoint=np.asarray(pose,float).copy()
        endpoint[:2]-=distance*np.array([math.cos(pose[2]),math.sin(pose[2])])
        if not self._planning_circle().clear(endpoint):return False
        if not path_clear(self.checker,np.array([pose,endpoint])):return False
        return self._select_linear_action('view_retreat',frame,pose,endpoint,-1)

'''+s[b:]
# View operation has original 24s local operation bound; fixed 3s reobserve unchanged.
s=s.replace("timeout=self.op['reobserve_s'] if kind in ('view_turn','reobserve') else self.op['local_entry_reference_max_s']", "timeout=self.op['reobserve_s'] if kind=='reobserve' else self.op['local_entry_reference_max_s']")
a=s.index("        if kind in ('view_turn','reobserve'):",s.index('    def _execute_action'))
b=s.index('        else:\n            self.travel_history.record',a)
s=s[:a]+'''        if kind=='view_turn':
            observation=self.target.latest_observation
            current=bool(observation is not None and
                0<=frame.time_s-observation['time_s']<=self.v4['identity_source_age_s'])
            restored=bool(current and observation['complete_view'] and observation.get('metric_ready'))
            if restored:
                if stopped:self._finish_action(frame,'observation_view_restored')
                else:self.status='v22_brake_for_restored_view'
                return np.zeros(2)
            source=self.odometry.source_pose(action['anchor'],action['origin'])
            error=wrap(source[2]+action['relative_yaw']-pose[2])
            if abs(error)<=self.op['staging_yaw_rad']:
                # Heading alone is not completion. Stop for an independent
                # current observation; unresolved cropping finishes as failure.
                if not stopped:return np.zeros(2)
                since=action.setdefault('observe_since_s',frame.time_s)
                if frame.time_s-since>=self.op['staging_observe_s']:
                    self._finish_action(frame,'observation_view_unresolved')
                else:self.status='v22_observe_after_heading'
                return np.zeros(2)
            command=np.array([0.,np.clip(1.5*error,-.2,.2)])
        elif kind=='reobserve':
            error=wrap(action['yaw']-pose[2])
            if abs(error)<=.025:
                if stopped:self._finish_action(frame,'recovery_completed')
                return np.zeros(2)
            command=np.array([0.,np.clip(1.5*error,-.2,.2)])
'''+s[b:]
s=s.replace("            if self.terminal:return np.zeros(2)\n        if self.target.fix is None:", """            # A rejected observation is still pending during its cooldown.
            # Do not fall through into a new millimetre-scale XY destination.
            self.status=self.status if self.terminal else 'v22_wait_for_reobserve'
            return np.zeros(2)
        if self.target.fix is None:""")
p.write_text(s)
