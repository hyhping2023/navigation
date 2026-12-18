"""Measured staging and near-field alignment, with no free-space authority."""
import math
import numpy as np
from rgbdnav.planning import advance, wrap
from rgbdnav.targets import vertical_plane


def configure(config):
    s=config['development']['stage2_navigation'];v=s.get('depth_v2',{})
    p=v.get('staged_approach',{})
    if not p:return config
    correspondence=p.get('qualified_outer_correspondence',{})
    if ('require_original_semantic_predicates' in correspondence and
            correspondence['require_original_semantic_predicates'] is not True):
        raise ValueError('Explicit semantic predicates may only strengthen correspondence')
    if correspondence and (correspondence.get('enabled') is not True or
            correspondence.get('categories')!=['sink'] or
            correspondence.get('maximum_plane_shift_m')!=.025 or
            correspondence.get('maximum_normal_change_rad')!=.08 or
            correspondence.get('requires_current_points') is not True or
            correspondence.get('writes_free_map') is not False or
            correspondence.get('motion_authority') is not False):
        raise ValueError('Qualified outer correspondence must retain original bounds and current measured support')
    values=[p.get(k,float('nan')) for k in ('front_standoff_m','position_tolerance_m',
        'minimum_handover_gap_m','maximum_handover_gap_m','maximum_lateral_m',
        'maximum_heading_error_rad','reserve_turn_rad','stopped_observation_s','maximum_refinement_s')]
    if (not np.isfinite(values).all() or p.get('enabled') is not True or
            p.get('revision')!='rgbd-v2-staged-approach-v1' or
            v.get('backend_mode')!='full_height_single_map' or
            v.get('full_height_map',{}).get('free_rule')!='measured_ray_crosses_column_endpoint_outside_column' or
            s.get('target_identity',{}).get('independent_of_endpoint') is not True or
            not .4<=p['front_standoff_m']<=.7 or not .03<=p['position_tolerance_m']<=.08 or
            not .25<=p['minimum_handover_gap_m']<p['front_standoff_m']<p['maximum_handover_gap_m']<=.8 or
            not 0<p['maximum_lateral_m']<=.12 or not 0<p['maximum_heading_error_rad']<=.8 or
            not .05<=p['reserve_turn_rad']<=.2 or not .2<=p['stopped_observation_s']<=1. or
            not 3<=p['minimum_observation_frames']<=10 or not 10<=p['maximum_refinement_s']<=60 or
            p.get('writes_free_map') is not False or p.get('reverse_allowed') is not False):
        raise ValueError('Explicit bounded measured staging contract required')
    o=p.get('outer_surface',{})
    if (o.get('enabled') is not True or o.get('categories') not in (['fridge'],['fridge','sink']) or not .1<=o.get('maximum_outward_shift_m',0)<=.4 or
            not 0<=o.get('maximum_inward_shift_m',-1)<=.05 or
            not .1<=o.get('minimum_height_m',0)<=.3 or not .02<=o.get('minimum_vertical_span_m',0)<=.08 or
            not .12<=o.get('minimum_overlap_m',0)<=.3 or not .05<=o.get('maximum_normal_change_rad',0)<=.25 or
            not 1000<=o.get('maximum_points',0)<=10000 or not 1<=o.get('maximum_hypotheses',0)<=10 or
            not .005<=o.get('voxel_m',0)<=.02):
        raise ValueError('Bounded observed outer support geometry required')
    if 'retained_outer_geometry_s' in p and (
            not .6<p['retained_outer_geometry_s']<=15. or p.get('minimum_retained_surface_observations')!=3):
        raise ValueError('Retained outer geometry needs three consistent sources and a bounded original age')
    recovery=p.get('outward_boundary_recovery',{})
    if recovery and (recovery.get('enabled') is not True or
            recovery.get('horizon_s')!=.4 or recovery.get('minimum_gain_m')!=.001 or
            recovery.get('maximum_speed_m_s')!=.06):
        raise ValueError('Outward staging recovery must retain bounded forward motion checks')
    identity=s.get('target_identity',{}).get('current_depth_reconfirmation',{})
    if identity and (identity.get('enabled') is not True or identity.get('categories')!=['sink'] or
            identity.get('revision')!='retained-finite-surface-current-target-depth-v1' or
            identity.get('writes_free_map') is not False or identity.get('refreshes_surface_geometry') is not False):
        raise ValueError('Current sink depth may refresh identity only, with unchanged finite geometry')
    if 'rescan_stale_identity_categories' in p and p['rescan_stale_identity_categories']!=['sink']:
        raise ValueError('Explicit stale-sink reobservation uses the existing bounded precision scan')
    parts=s.get('semantic_experiment',{}).get('sink_parts',{})
    if parts.get('retain_known_faucet',False) and (parts.get('enabled') is not True or
            not identity.get('enabled',False) or 'sink' not in o['categories']):
        raise ValueError('Known faucet needs an established sink and measured outer support')
    stable=p.get('stable_outer_reference',{})
    if stable and stable!=dict(enabled=True,categories=['sink'],minimum_observations=3,minimum_span_s=.3):
        raise ValueError('Stable sink outer reference needs three independent observations')
    precise=p.get('close_precision',{})
    if precise and precise not in [dict(enabled=True,categories=['sink'],lateral_tolerance_m=.025,
            yaw_tolerance_rad=yaw,maximum_heading_offset_rad=.45) for yaw in (.006,.012)]:
        raise ValueError('Explicit sink precision retains native speed and swept motion gates')
    extent=s.get('target_geometry',{}).get('close_view_extent',{})
    if extent and (extent!=dict(enabled=True,categories=['sink'],minimum_observations=3,minimum_span_s=.3,
            maximum_age_s=15.,maximum_relative_pose_budget_m=.025,maximum_center_disagreement_m=.025,
            maximum_heading_error_rad=.2,minimum_width_ratio=.8,writes_free_map=False,
            refreshes_semantic_identity=False) or not stable or not precise or
            s['target_geometry']['maximum_correction_m']!=.1):
        raise ValueError('Close-view extent needs bounded independent measured geometry')
    departure=p.get('source_departure',{})
    if departure:
        base=dict(enabled=True,front_standoff_m=.17,longitudinal_tolerance_m=.008,
            uses_task_categories_only=True,motion_authority=False)
        adaptive=dict(base,front_standoff_m=.12,turn_reserve=dict(enabled=True,
            standoffs_m=[.12,.145,.17,.195,.22,.245,.27],angle_rad=math.pi/2,rate_rad_s=.2,
            maximum_candidates=15,motion_authority=False))
        if departure not in (base,adaptive) or not precise:
            raise ValueError('Source departure needs bounded current-map geometry and task categories only')
    refined=p.get('refined_target_approach',{})
    if refined and (refined!=dict(enabled=True,categories=['sink'],minimum_acquisition_gap_m=.4,
            maximum_heading_offset_rad=.65,forward_heading_error_rad=.08,
            minimum_steering_lookahead_m=.08,
            block_raw_center_fallback=True,motion_authority=False) or not extent or not precise):
        raise ValueError('Refined target acquisition must retain bounded measured geometry and live motion gates')
    entry=p.get('precision_entry',{})
    if entry and (entry!=dict(enabled=True,categories=['sink'],outward_offset_m=.08,
            position_tolerance_m=.015,yaw_tolerance_rad=.025,travel_heading_error_rad=.04,
            maximum_final_heading_error_rad=.08,requires_qualified_reference=True,
            writes_free_map=False,motion_authority=False) or not refined or
            not p.get('qualified_goal_reference',{}).get('enabled',False) or
            correspondence.get('require_original_semantic_predicates') is not True):
        raise ValueError('Measured precision entry retains original qualified geometry and all live motion gates')
    checkpoint=p.get('qualified_entry_checkpoint',{})
    if checkpoint and (checkpoint!=dict(enabled=True,categories=['sink'],
            requires_fresh_qualified_outer=True,uses_original_support_age_limit=True,
            requires_fresh_identity_to_start=True,requires_fresh_identity_at_checkpoint=True,
            refreshes_semantic_identity=False,motion_authority=False,writes_free_map=False) or not entry):
        raise ValueError('Entry checkpoint needs the original qualified reference and fresh measured outer support')
    projection=p.get('source_normal_extent_projection',{})
    if projection and (projection!=dict(enabled=True,categories=['sink'],uses_original_source_normal=True,
            refreshes_source_time=False,updates_semantic_identity=False,writes_free_map=False,
            motion_authority=False) or not extent or not p.get('qualified_goal_reference',{}).get('enabled',False)):
        raise ValueError('Extent projection must retain its original measured normal, source age and geometry bounds')
    arrival=p.get('precision_arrival_region',{})
    if arrival and (arrival!=dict(enabled=True,categories=['sink'],longitudinal_fraction=.5,
            uses_original_tolerances=True,requires_stopped_native_endpoint=True,
            writes_free_map=False,motion_authority=False) or not entry):
        raise ValueError('Precision connection must stay inside original arrival tolerances and certify its stopped native endpoint')
    retained_identity=p.get('identity_with_retained_outer',{})
    reference=p.get('qualified_goal_reference',{})
    priority=p.get('qualified_identity_priority',{})
    if priority and (priority!=dict(enabled=True,categories=['sink'],require_qualified_reference=True,
            refreshes_geometry=False,writes_free_map=False,motion_authority=False) or not reference):
        raise ValueError('Qualified sink identity must retain measured geometry and existing current-depth association')
    survey=p.get('handover_survey',{})
    if survey and (survey!=dict(enabled=True,from_categories=['sink'],categories=['fridge'],
            angles_rad=[math.pi/2,-math.pi/2],rate_rad_s=.3,maximum_s=10.,hold_s=.6,
            minimum_frames=3,maximum_views=1,writes_free_map=False,motion_authority=False) or
            not priority or survey['maximum_s']>s['views']['one_view_budget_s']):
        raise ValueError('Handover survey requires one bounded current-map view within the existing observation budget')
    terminal_choice=p.get('forward_terminal_pose_choice',{})
    if terminal_choice and (terminal_choice!=dict(enabled=True,categories=['sink'],source_only=True,
            maximum_goal_distance_m=.12,maximum_selections=2,motion_authority=False,writes_free_map=False)
            or not reference or not departure.get('turn_reserve')):
        raise ValueError('Forward terminal pose choice requires original source envelope and current full rotation/exit proofs')
    if reference and (reference!=dict(enabled=True,categories=['sink'],maximum_original_age_s=45.,
            maximum_initial_age_s=15.,maximum_relative_pose_budget_m=.025,maximum_plane_shift_m=.025,
            maximum_normal_change_rad=.08,maximum_center_shift_m=.025,writes_free_map=False,motion_authority=False)
            or not refined or not stable or not retained_identity or
            p.get('rescan_stale_identity_categories')!=['sink']):
        raise ValueError('Qualified precision reference retains original sources, pose budget and live motion checks')
    identity_age=reference['maximum_original_age_s'] if reference else 15.
    if retained_identity and (retained_identity!=dict(enabled=True,categories=['sink'],
            maximum_source_age_s=identity_age,minimum_support_observations=3,refreshes_geometry=False,
            motion_authority=False) or not refined or
            parts.get('observe_with_primary') is not True or parts.get('prefer_depth_verifiable_pair') is not True or
            parts.get('retain_known_faucet') is not True or p.get('retained_outer_geometry_s')!=15.):
        raise ValueError('Current component identity needs qualified independently aged outer geometry')
    return config


def outer_support_patch(points,fix,pose,config,settings):
    """Associate an observed facade in front of the retained semantic plane.

    All raw returns still enter the obstacle map. Spatial balancing here only
    bounds surface fitting; this estimate neither clears cells nor confirms an
    object. Horizontal floors/tops and unrelated side faces are rejected.
    """
    p=config['development']['stage2_navigation']['depth_v2']['staged_approach']['outer_surface']
    points=np.asarray(points);n=np.asarray(fix['normal']);surface=np.asarray(fix['surface'])
    tangent=np.array([-n[1],n[0]]);low,high=fix['finite_edge_tangent_interval_m']
    shift=(points[:,:2]-surface[:2])@n;along=points[:,:2]@tangent
    top=config['development']['stage2_navigation']['depth_v2']['full_height_map']['body_bounds_m'][1][2]
    good=(shift>=-p['maximum_inward_shift_m'])&(shift<=p['maximum_outward_shift_m'])
    good&=(along>=low-settings['edge_overlap_tolerance_m'])&(along<=high+settings['edge_overlap_tolerance_m'])
    good&=(points[:,2]>=p['minimum_height_m'])&(points[:,2]<=top)
    working=points[good]
    if not len(working):return None
    _,ids=np.unique(np.floor(working/p['voxel_m']).astype(np.int64),axis=0,return_index=True)
    working=working[np.sort(ids)]
    if len(working)>p['maximum_points']:
        working=working[np.linspace(0,len(working)-1,p['maximum_points'],dtype=int)]
    options=[];docking=config['docking']
    # Separate parallel facades before fitting: a dominant refrigerator door
    # must not hide the much smaller, protruding counter front. Every fit is
    # still constrained by measured extent, vertical span and the target normal.
    shifts=(working[:,:2]-surface[:2])@n
    bins=np.floor(shifts/.025).astype(int);keys,counts=np.unique(bins,return_counts=True)
    seeds=[]
    for i in np.argsort(-counts,kind='stable'):
        centre=(keys[i]+.5)*.025
        if all(abs(centre-v)>=.045 for v in seeds):seeds.append(centre)
        if len(seeds)>=p['maximum_hypotheses']:break
    for centre in seeds:
        patch=working[abs(shifts-centre)<=.035]
        fitted=vertical_plane(patch,docking)
        if fitted is None:continue
        anchor,normal,quality=fitted
        if normal@(pose[:2]-anchor[:2])<0:normal=-normal
        residual=abs((patch[:,:2]-anchor[:2])@normal)
        measured=patch[residual<=docking['plane_tolerance_m']]
        if not len(measured):continue
        values=measured[:,:2]@tangent
        overlap=min(high,float(np.quantile(values,.98)))-max(low,float(np.quantile(values,.02)))
        span=float(np.quantile(measured[:,2],.98)-np.quantile(measured[:,2],.02))
        outward=float((anchor[:2]-surface[:2])@n)
        if (normal@n>=math.cos(p['maximum_normal_change_rad']) and
                overlap>=p['minimum_overlap_m'] and span>=p['minimum_vertical_span_m'] and
                -p['maximum_inward_shift_m']<=outward<=p['maximum_outward_shift_m'] and
                normal@(np.asarray(fix['center'])[:2]-anchor[:2])<=.04):
            options.append(dict(surface=anchor,normal=normal,quality=quality,
                visible_patch_overlap_m=overlap,visible_patch_vertical_span_m=span,
                measured_points=len(measured),plane_shift_m=abs(outward),outward_shift_m=outward,
                geometry_kind='observed_outer_support',free_space_authority=False))
    return max(options,key=lambda x:(x['outward_shift_m'],x['quality']),default=None)


class StagedApproach:
    def __init__(self,settings):
        self.settings=settings;self.reset()

    def reset(self):
        old=getattr(self,'precision_reference',None)
        if old is not None:old.invalidate('new_task')
        from .precision_reference import QualifiedGoalReference
        reference=self.settings.get('qualified_goal_reference',{})
        self.precision_reference=QualifiedGoalReference(reference) if reference.get('enabled',False) else None
        from .precision_entry import PrecisionEntry
        entry=self.settings.get('precision_entry',{})
        self.precision_entry=PrecisionEntry(entry,self.settings.get('precision_arrival_region')) if entry.get('enabled',False) else None
        self.entered=None;self.hold=[];self.epoch=None;self.known=False;self.last={}
        self.scan_index=0;self.scan_until=None

    def target_known(self,p,frame):
        return bool(p.target.complete_anchor and p.target.fix is not None and
            0<=frame.time_s-p.target.fix['time_s']<p.settings['docking']['target_memory_s'])

    def staging_goal(self,p):
        return p.target.candidate_pose(self.settings['front_standoff_m'],0.)

    def geometry(self,p,pose):
        goal=self.staging_goal(p);n=-np.array([math.cos(goal[2]),math.sin(goal[2])])
        tangent=np.array([-n[1],n[0]]);delta=pose[:2]-goal[:2]
        return goal,float(delta@n+self.settings['front_standoff_m']),float(delta@tangent)

    def turn_room(self,p,pose,yaw):
        if not p.checker.assess(pose)['valid']:return False
        for angle in (yaw,yaw-self.settings['reserve_turn_rad'],yaw+self.settings['reserve_turn_rad']):
            error=wrap(angle-pose[2])
            if abs(error)>1e-6 and not p.checker.motion(pose,np.array([0.,math.copysign(.2,error)]),abs(error)/.2):
                return False
        return True

    def travel_override(self,p,frame,pose,stopped):
        if not self.target_known(p,frame):
            self.known=False;return None
        if not self.known:
            # A newly confirmed identity ends exploratory observation tasks.
            if p.view is not None:p.view_total_s+=max(0.,frame.time_s-p.view['started'])
            p.view=None;p.pending_observation=None;p.preemptive_stop=None
            p.route=None;p.semantic_search_state=None;self.known=True
        goal,gap,lateral=self.geometry(p,pose)
        distance=float(np.linalg.norm(goal[:2]-pose[:2]));yaw=abs(wrap(goal[2]-pose[2]))
        self.last=dict(status='fast_staging_transit',staging_goal_se2=goal.tolist(),
            estimated_front_gap_m=gap,lateral_m=lateral,heading_error_rad=yaw,
            final_endpoint_required_for_handover=False,motion_authority=False)
        near=(distance<=self.settings['position_tolerance_m'] or
              self.settings['minimum_handover_gap_m']<=gap<=self.settings['front_standoff_m'] and
              abs(lateral)<=self.settings['maximum_lateral_m'])
        if not near:return None
        transit=getattr(p,'continuous_transit',None)
        if transit is not None:transit.reset('staging_boundary')
        p.route=None
        p.action_audit=dict(planning_goal_role='target_staging_approach',planning_goal_se2=goal.tolist(),
            planning_goal_route_certified=False,route_certified=False,route_map_revision=None)
        room=(self.settings['minimum_handover_gap_m']<=gap<=self.settings['maximum_handover_gap_m'] and
              abs(lateral)<=self.settings['maximum_lateral_m'] and self.turn_room(p,pose,goal[2]))
        if not room:
            p.status='depth_v2_staging_turn_space_unavailable';self.last['status']=p.status
            if self.settings.get('outward_boundary_recovery',{}).get('enabled',False):
                # A nearby pose without turn room is not an arrival. Let the
                # usual planner reconnect to the measured staging goal.
                return None
            return np.zeros(2)
        if yaw>self.settings['maximum_heading_error_rad']:
            command=np.array([0.,np.clip(wrap(goal[2]-pose[2])*1.5,-.25,.25)])
            p.status='depth_v2_staging_coarse_heading'
            return command if p._gate(pose,command) else np.zeros(2)
        p.status='depth_v2_staging_brake_for_refinement'
        if stopped:
            p.stage=3;self.entered=frame.time_s;self.hold=[];self.epoch=p.grid.geometry_epoch
            p.arrival_frames=[];p.last_detection_s=-math.inf
            p.approach_corridor_prepared=True
            p.status='depth_v2_staging_handover';self.last.update(status=p.status,handover_time_s=frame.time_s,
                handover_pose_se2=np.asarray(pose).tolist(),turn_sweep_checked=True)
        return np.zeros(2)

    def guard_transit(self,p,frame,pose,command):
        if p.stage!=2 or command[0]<=0 or not self.target_known(p,frame):return command
        goal,gap,lateral=self.geometry(p,pose)
        recovery=self.settings.get('outward_boundary_recovery',{})
        boundary=self.settings['front_standoff_m']-self.settings['position_tolerance_m']
        if recovery.get('enabled',False) and gap<boundary:
            command=np.array(command,copy=True);command[0]=min(command[0],recovery['maximum_speed_m_s'])
        future=advance(pose,command,.4)
        _,future_gap,_=self.geometry(p,future)
        # Stop every approach branch at the staging boundary, including old
        # exploration commitments and independently certified route prefixes.
        if abs(lateral)<=.5 and future_gap<self.settings['front_standoff_m']-self.settings['position_tolerance_m']:
            if recovery.get('enabled',False) and gap<boundary and command[0]<=recovery['maximum_speed_m_s']:
                # For a constant unicycle command, gap velocity is v*n.heading.
                # Check endpoints AND every interior extremum of that velocity:
                # an arc may end farther out after first moving inward.
                n=-np.array([math.cos(goal[2]),math.sin(goal[2])])
                phase=pose[2]-math.atan2(n[1],n[0]);end=phase+command[1]*.4
                lo,hi=sorted((phase,end));angles=[lo,hi]
                angles += [k*math.pi for k in range(math.ceil(lo/math.pi),math.floor(hi/math.pi)+1)]
                monotone=min(math.cos(a) for a in angles)>=-1e-10
                gain=future_gap-gap
                allowed=bool(monotone and gain>=recovery['minimum_gain_m'] and
                    p.checker.motion(pose,command,.4) and p._gate(pose,command))
                self.last['outward_boundary_recovery']=dict(source_sequence=int(frame.sequence),
                    source_time_s=float(frame.time_s),current_gap_m=gap,future_gap_m=future_gap,
                    monotone_outward=monotone,accepted=allowed,
                    motion_authority='current_sweep_and_native_lease_only')
                if allowed:
                    p.status='depth_v2_staging_outward_recovery'
                    return command
            p.status='depth_v2_staging_boundary_brake'
            if p.continuous_transit is not None:p.continuous_transit.reset('staging_boundary')
            p.route=None;return np.zeros(2)
        return command

    def align(self,p,frame,pose,stopped):
        if self.entered is None:self.entered=frame.time_s
        if frame.time_s-self.entered>self.settings['maximum_refinement_s']:
            p.status='depth_v2_precision_observation_timeout';p.terminal=True;return np.zeros(2)
        if self.epoch!=p.grid.geometry_epoch:
            self.hold=[];self.epoch=p.grid.geometry_epoch;p.arrival_frames=[]
        if not self.target_known(p,frame):
            p.status='depth_v2_precision_target_reobservation';p.arrival_frames=[];return np.zeros(2)
        if (not self.hold or len(self.hold)<self.settings['minimum_observation_frames'] or
                self.hold[-1][1]-self.hold[0][1]<self.settings['stopped_observation_s']-1e-8):
            if stopped and (not self.hold or frame.sequence!=self.hold[-1][0]):
                self.hold.append((frame.sequence,frame.time_s))
            elif not stopped:self.hold=[]
            p.status='depth_v2_precision_fresh_depth_hold';return np.zeros(2)
        assessment,goal=p.docking_candidates.assess(p.target,p.checker,pose);p.goal_assessment=assessment
        reference=self.precision_reference
        if reference is not None and reference.invalidated:
            reference.invalidated=False;self.hold=[];p.arrival_frames=[]
            p.status='depth_v2_precision_reference_changed_hold';return np.zeros(2)
        support=p.target.current_support.planning_geometry(p.target.fix)
        self.last.update(status='precision',support_source_sequence=None if support is None else support['sequence'],
            support_geometry_age_s=None if support is None else support.get('observation_age_s'),
            retained_support_geometry=False if support is None else support.get('retained_measured_geometry',False),
            final_endpoint_status=assessment['status'],precision_map_revision=p.grid.revision)
        outer_categories=self.settings['outer_surface']['categories']
        semantic_age=frame.time_s-p.target.fix.get('geometry_source_time_s',p.target.fix['time_s'])
        geometry_current=(support is not None or p.category not in outer_categories and
            0<=semantic_age<=p.settings['current_support_geometry']['maximum_age_s'])
        semantic_current=(p.category not in self.settings.get('rescan_stale_identity_categories',[]) or
            p.target.confirmed(frame.time_s))
        refinement=self.settings.get('refined_target_approach',{})
        needs_extent=refinement.get('enabled',False) and p.category in refinement['categories']
        extent_ready=bool(support is not None and support.get('target_extent') is not None)
        if reference is not None and not reference.ever_qualified and extent_ready:
            extent_ready=all(0<=frame.time_s-stamp<=reference.settings['maximum_initial_age_s']
                for stamp in [support['time_s'],support['target_extent']['time_s']])
        if needs_extent:
            self.last['precision_extent_ready']=extent_ready
            if not extent_ready:
                # Before the first qualified centre, a short certified advance
                # may improve visibility while retaining about 40 cm of room.
                # An expired known centre instead stops and is reacquired.
                observer=p.target.current_support
                measured=observer.association_geometry(p.target.fix)
                fresh=(measured is not None and 0<=frame.time_s-measured['time_s']<=
                    p.settings['current_support_geometry']['maximum_age_s'])
                if fresh and observer.extent.source is None and semantic_current:
                    n=np.asarray(measured['normal'])
                    front=max(b['center'][0]+b['size'][0]/2 for b in p.config['robot']['collision_boxes_base'])
                    gap=float((pose[:2]-np.asarray(measured['surface'])[:2])@n-front)
                    self.last['extent_acquisition_gap_m']=gap
                    yaw=math.atan2(-n[1],-n[0])
                    if (gap-.03*.4>=refinement['minimum_acquisition_gap_m'] and
                            abs(wrap(yaw-pose[2]))<=refinement['forward_heading_error_rad']):
                        command=np.array([.03,0.])
                        if p._gate(pose,command):
                            p.action_audit=dict(assessment,planning_goal_role='target_extent_observation_approach',
                                planning_goal_se2=advance(pose,command,.4).tolist(),
                                route_certified=False,planning_goal_route_certified=False,
                                extent_acquisition=True,map_revision=p.grid.revision)
                            p.arrival_frames=[];p.status='depth_v2_precision_extent_acquisition_advance'
                            return command
        if p.category in self.settings.get('rescan_stale_identity_categories',[]):
            self.last['precision_semantic_current']=semantic_current
        if geometry_current and assessment['status']=='certified_endpoint' and (not needs_extent or extent_ready):
            continuation=self.continue_entry_checkpoint(p,frame,pose,goal,stopped,support,semantic_current)
            if continuation is not None:return continuation
        if (geometry_current and assessment['status']=='certified_endpoint' and semantic_current and
                (not needs_extent or extent_ready)):
            if not p.checker.assess(pose)['valid']:
                p.arrival_frames=[];p.status='depth_v2_precision_current_body_not_clear';return np.zeros(2)
            if reference is not None and p.category in reference.settings['categories'] and not reference.active:
                if not reference.commit(p.target,pose,goal,assessment):
                    p.arrival_frames=[];p.status='depth_v2_precision_reference_qualification';return np.zeros(2)
                goal=reference.goal(p.target.slam)
            entry=self.precision_entry
            if entry is not None and p.category in entry.settings['categories']:
                command=entry.command(p,frame,pose,goal,stopped)
                self.last['precision_entry']=dict(entry.last)
                if command is not None:return command
            p.action_audit=dict(assessment,planning_goal_role='precision_docking',
                planning_goal_se2=goal.tolist(),route_certified=False,planning_goal_route_certified=False)
            # Original final tolerances and fresh semantic arrival checks stay
            # in force. Each low-speed command is certified against the live map.
            from femto_dev.close_approach import CloseApproachPolicy
            command=CloseApproachPolicy._align(p,frame,pose,stopped)
            turn=getattr(p.target,'departure_turn_settings',None)
            if reference is not None and p.terminal and p.status=='arrived_rgbd_confirmed' and turn is not None:
                from femto_dev.stage2_docking3d import DockingCandidates
                if DockingCandidates.departure_turn(p.checker,pose,turn) is None:
                    p.terminal=False;p.arrival_frames=[];self.hold=[]
                    reference.invalidate('actual_arrival_departure_turn_blocked')
                    p.status='depth_v2_precision_actual_departure_blocked'
                    return np.zeros(2)
            return command
        p.arrival_frames=[]
        # Keep refinement ownership when the endpoint needs a new view. Do not
        # return to stage two and walk towards a blocked estimated endpoint.
        if goal is None:goal=p.target.goal()
        offsets=(0.,.12,-.12,0.)
        yaw=goal[2]+offsets[self.scan_index%len(offsets)]
        error=wrap(yaw-pose[2]);p.status=('depth_v2_precision_reobserve_target' if not semantic_current else
            'depth_v2_precision_observe_target_extent' if needs_extent and not extent_ready else
            'depth_v2_precision_observe_support')
        if abs(error)>.025:
            command=np.array([0.,np.clip(error*1.5,-.2,.2)])
            return command if p._gate(pose,command) else np.zeros(2)
        if stopped:
            if self.scan_until is None:self.scan_until=frame.time_s+.5
            elif frame.time_s>=self.scan_until:
                self.scan_index+=1;self.scan_until=None;p.last_detection_s=-math.inf
        return np.zeros(2)

    def continue_entry_checkpoint(self,p,frame,pose,goal,stopped,support,semantic_current):
        """Finish an already started geometric checkpoint; never refresh identity.

        A transient SAM miss must not counter-turn an in-progress entry back
        towards the final normal. Fresh real outer matches and the unchanged
        reference/endpoint/deadline remain necessary. Final docking still
        passes the original fresh semantic gate above.
        """
        settings=self.settings.get('qualified_entry_checkpoint',{})
        entry=self.precision_entry;reference=self.precision_reference
        if (not settings.get('enabled',False) or semantic_current or
                p.category not in settings['categories'] or entry is None or reference is None or
                not reference.active or entry.commit!=reference.commits):return None
        p.arrival_frames=[]
        def identity_hold():
            p.status='depth_v2_precision_entry_checkpoint_identity_hold'
            if not entry.checkpoint_identity_requested:
                p.last_detection_s=-math.inf;entry.checkpoint_identity_requested=True
            entry.last.update(status='checkpoint_requires_fresh_identity',phase='ready',
                semantic_current=False,semantic_confirmation_refreshed=False,motion_authority=False)
            self.last['precision_entry']=dict(entry.last)
            return np.zeros(2)
        if entry.phase=='ready':return identity_hold()
        limit=p.settings['current_support_geometry']['maximum_age_s']
        if (support is None or not support.get('qualified_outer_correspondence',False) or
                support.get('correspondence_reference_sequence')!=reference.reference['outer_sequence'] or
                not 0<=frame.time_s-support['time_s']<=limit or support['sequence']>frame.sequence):return None
        if not p.checker.assess(pose)['valid']:
            p.status='depth_v2_precision_entry_checkpoint_body_not_clear';return np.zeros(2)
        command=entry.command(p,frame,pose,goal,stopped)
        entry.last.update(qualified_identity_guidance=True,semantic_current=False,
            semantic_confirmation_refreshed=False,current_patch_sequence=support['sequence'],
            current_patch_age_s=frame.time_s-support['time_s'],maximum_current_patch_age_s=limit,
            original_refinement_deadline_s=self.entered+self.settings['maximum_refinement_s'])
        self.last['precision_entry']=dict(entry.last)
        if entry.phase=='ready':return identity_hold()
        return np.zeros(2) if command is None else command
