"""Check v27 planning evidence against each reconstructed current causal map."""
import numpy as np

class RouteAudit:
    def __init__(self,config):
        self.config=config;self.events=[];self.issues=[];self.seen=set()
        self.reconnect=[];self.connectors=[];self.memory={};self.cache=None;self.previous=None

    def record(self,kind,row,checks,**extra):
        item=dict(kind=kind,sequence=row['observation_sequence'],time_s=row['observation_time_s'],
            leg=row['leg'],checks=checks,passed=bool(all(checks.values())),**extra)
        self.events.append(item)
        if not item['passed']:self.issues.append(item)

    def update(self,row,checker):
        from rgbd_v3.geometry import CircleMap
        from rgbd_v3.transit_clearance import ReservedRoutes,translation_cover,path_deviation
        from rgbd_v4.route_memory import route_proof
        v=row['v4'];recovery=v['recovery'];stamp=row['observation_time_s'];pose=np.asarray(row['estimated_pose_se2'])
        cfg=self.config['development']['stage2_navigation']['v3']
        reserve=cfg['transit_tracking_reserve_m']+translation_cover(self.config['execution']['control_hz'],cfg['transit_speed_m_s'],cfg['exploration_speed_m_s'])
        def routes():
            key=(checker.grid.geometry_epoch,checker.grid.revision,None if checker.anchor is None else tuple(checker.anchor))
            if self.cache is None or self.cache[0]!=key:
                self.cache=(key,ReservedRoutes(CircleMap.from_checker(checker,v['circle_radius_m']),reserve))
            return self.cache[1]
        if recovery['point_blacklist_used'] or recovery['time_expiry_grants_route']:
            self.record('memory_contract',row,dict(no_point_blacklist=not recovery['point_blacklist_used'],no_timer_permission=not recovery['time_expiry_grants_route']))
        failures=v['failed_routes'];key=row['leg']
        previous=self.memory.get(key,set());current={(f['time_s'],f['reason']) for f in failures}
        if not previous<=current:self.record('failure_memory',row,dict(records_preserved=False))
        self.memory[key]=current
        recheck=recovery.get('route_recheck');path=v.get('transit_path')
        if recheck and abs(stamp-recheck['time_s'])<1e-8:
            if not (recheck['current_map_rechecked'] and not recheck['timer_used'] and not recheck['free_space_written'] and abs(recheck['tracking_reserve_m']-reserve)<1e-10):
                self.record('route_recheck_contract',row,dict(original_reserve_and_current_map=False))
            if path is not None and len(path)>=2 and v.get('transit_role') in ('target','exploration','bearing_observation') and recheck['route_passed'] and np.allclose(path[0],recheck['start']) and np.allclose(path[-1],recheck['destination']):
                self.record('selected_transit_route',row,dict(current_map_route_proof=bool(route_proof(routes(),path))),path=path,reserve_m=reserve,role=v.get('transit_role'))
        for event in v.get('transfer_observation',{}).get('events',[]):
            if event['event']!='observation_position_selected' or event['sequence']!=row['observation_sequence']:continue
            q=np.asarray(event['point']);center=np.asarray(event['center'])
            checks=dict(original_reserved_circle=bool(routes().clear(q)),
                inside_requested_disk=bool(np.linalg.norm(q-center[:2])<=1.5+1e-8),
                no_front_prerequisite=event['front_required'] is False)
            if event['already_in_range']:checks['actual_position']=bool(np.allclose(q,pose[:2]))
            else:checks['current_reserved_route']=bool(path is not None and np.allclose(path[-1],q) and route_proof(routes(),path))
            self.record('transfer_observation_position',row,checks,point=q.tolist())
        action=recovery.get('active');continuation=recovery.get('continuation')
        if action and action['kind']=='body_recovery' and (row['leg'],action['id']) not in self.seen:
            self.seen.add((row['leg'],action['id']))
            if continuation['required']:
                tail=continuation['proposed_route']
                self.record('body_selection_continuation',row,dict(selected_now=abs(stamp-continuation['selected_s'])<1e-8,
                    endpoint_matches=bool(np.allclose(tail[0],continuation['proposed_endpoint'])),
                    current_reserved_tail=bool(route_proof(routes(),tail))),path=tail)
        if row['status']=='v27_recovery_route_ready':
            region=v['formal_staging_region'];tail=continuation['continuation_route']
            self.record('actual_recovery_continuation',row,dict(current_time=abs(continuation['checked_s']-stamp)<1e-8,
                confirmed=continuation['actual_continuation_confirmed'],formal_goal_matches=continuation['formal_goal_matches'],
                original_circle_endpoint=bool(routes().base.clear(pose,self.config['development']['stage2_navigation']['operable']['target_endpoint_tolerance_m'])),
                stopped=bool(np.max(abs(np.asarray(row['receiver_applied_vw'])))<=.005),
                starts_at_actual_estimate=bool(np.allclose(tail[0],pose[:2])),same_goal=bool(np.allclose(tail[-1],region['center'])),
                installed_tail=bool(np.allclose(tail,path)),current_reserved_tail=bool(route_proof(routes(),tail))),path=tail)
        if row['status']=='v4_reconnect_route_from_current_pose':
            prior=None if self.previous is None else self.previous['v4'].get('transit_path')
            deviation=None if prior is None else float(path_deviation(pose,np.array(prior)))
            self.reconnect.append(dict(sequence=row['observation_sequence'],time_s=stamp,leg=row['leg'],prior_path=prior,deviation_m=deviation))
            self.record('deviation_stop',row,dict(zero_command=not np.any(row['command_vw']),path_released=path is None,
                original_deviation_limit=deviation is not None and deviation>cfg['transit_replan_deviation_m']-1e-8),prior_path=prior,deviation_m=deviation)
        tracking=v.get('route_tracking')
        if tracking and tracking.get('connector_required'):
            self.connectors.append(dict(sequence=row['observation_sequence'],time_s=stamp,tracking=tracking,command_vw=row['command_vw'],status=row['status']))

        self.previous=row

    def result(self):
        return dict(passed=not self.issues,issues=self.issues,events=self.events,reconnect_events=self.reconnect,
            connector_frames=self.connectors,retained_failure_count_by_leg={str(k):len(v) for k,v in self.memory.items()},
            scope='Current causal-map proofs for recorded selected transit routes, all selected body continuations and actual continuation-ready events; native execution checks remain separate.',
            new_navigation_or_model_calls=0)
