"""Reachable observation poses ranked against the actual rejected body volume."""
import math
import time
import numpy as np
from scipy.spatial import cKDTree
from .three_stage import inside_boxes
from rgbdnav.contracts import base_from_optical, pose_matrix, transform, project_depth
from rgbdnav.planning import advance, wrap


def potential_visibility(grid, pose, points):
    """Prediction only: no occupancy/free evidence is written by this function."""
    points = np.asarray(points,float).reshape(-1,3)
    if not len(points):
        return np.zeros(0,bool)
    camera = grid.camera
    map_from_camera = pose_matrix(pose)@base_from_optical(camera)
    optical = transform(points,np.linalg.inv(map_from_camera))
    z = optical[:,2]
    k = np.asarray(camera['K'])
    uv = optical[:,:2]/np.maximum(z[:,None],1e-9)*np.diag(k)[:2]+k[:2,2]-camera['pixel_center_offset']
    valid = ((z >= camera['depth_min_m']) & (z <= grid.p['integration_max_depth_m']) &
             (uv >= 1).all(1) & (uv < [camera['width']-2,camera['height']-2]).all(1))
    if grid.config['development']['depth'].get('circular_valid_region',True):
        valid &= (np.linalg.norm(uv+.5-[camera['width']/2,camera['height']/2],axis=1)
                  <= camera['width']/2-2)
    origin = map_from_camera[:3,3]
    length = np.linalg.norm(points-origin,axis=1)
    steps = max(2,int(np.ceil(length.max()/(grid.resolution*.5))))
    # Include the robot's physical geometry in visibility prediction; self
    # masking removes returns, and cannot make an occluded ray visible.
    ids = np.flatnonzero(valid)
    if len(ids):
        rays = origin+np.linspace(0.,.98,steps)[:,None,None]*(points[ids]-origin)[None,:,:]
        flat = rays.reshape(-1,3)
        cells = grid.cells(flat[:,:2])
        zi = np.floor((flat[:,2]-grid.p['z_min_m'])/grid.z_resolution).astype(int)
        inside = grid.inside(cells)&(zi>=0)&(zi<len(grid.z))
        hits = np.zeros(len(flat),bool)
        hits[inside] = grid.occupied[cells[inside,0],cells[inside,1],zi[inside]]
        if hasattr(grid,'plane_settings') and not getattr(grid,'ray_rule',False):
            # Exact ray/plane crossings; storage spacing is not slab thickness.
            hits[:]=False
            for layer,height in enumerate(grid.z):
                delta=points[ids]-origin
                t=np.divide(height-origin[2],delta[:,2],out=np.full(len(ids),np.nan),where=abs(delta[:,2])>1e-14)
                cross=(t>0)&(t<.98)
                ci=np.flatnonzero(cross)
                ij=grid.cells(origin[:2]+t[ci,None]*delta[ci,:2])
                inside_cross=grid.inside(ij);ci=ci[inside_cross];ij=ij[inside_cross]
                valid[ids[ci]]&=~grid.occupied[ij[:,0],ij[:,1],layer]
        own = inside_boxes(transform(flat,np.linalg.inv(pose_matrix(pose))),
                           grid.config['robot']['collision_boxes_base'])
        valid[ids] &= ~(hits|own).reshape(steps,len(ids)).any(axis=0)
    return valid


def volume_corners(grid, points):
    """The exact same probe box is used for frustum and return predictions."""
    points=np.asarray(points,float).reshape(-1,3)
    if hasattr(grid,'plane_settings'):
        signs=np.array([[i,j,0.] for i in [-1,1] for j in [-1,1] for _ in range(2)])
        return points[:,None,:]+signs[None,:,:]*grid.resolution/2
    fine_size=np.array([grid.resolution/4,grid.resolution/4,grid.z_resolution/2])
    origin=np.array([*grid.origin,grid.p['z_min_m']])
    fine_centers=origin+(np.floor((points-origin)/fine_size)+.5)*fine_size
    fine=(abs(fine_centers-points)<1e-9).all(axis=1)
    half=np.where(fine[:,None],fine_size/2,np.array([grid.resolution,grid.resolution,grid.z_resolution])/2)
    signs=np.array([[i,j,k] for i in [-1,1] for j in [-1,1] for k in [-1,1]])
    return points[:,None,:]+signs[None,:,:]*half[:,None,:]


def potential_volume_visibility(grid, pose, points):
    """Conservative eight-corner view prediction, never a free certificate."""
    corners=volume_corners(grid,points)
    return potential_visibility(grid,pose,corners.reshape(-1,3)).reshape(len(corners),8).all(axis=1)


class ObservationPlanner:
    def __init__(self, config):
        self.settings = config['development']['stage2_navigation']['views']
        self.last_search = {}
        self.search_origin = None
        self.search_attempts = {}

    def probes(self, checker, report, pose, goal=None):
        maximum = self.settings['maximum_blocker_probes']
        missing = np.asarray([] if report is None else report.get('missing_xyz',[]),float).reshape(-1,3)
        if len(missing):
            return missing[np.linspace(0,len(missing)-1,min(maximum,len(missing)),dtype=int)]
        # Exploration without an attempted route still asks about real unknown
        # 3D samples in the forward body corridor, never a fabricated free fan.
        yaw = pose[2] if goal is None else math.atan2(goal[1]-pose[1],goal[0]-pose[0])
        direction = np.array([math.cos(yaw),math.sin(yaw)])
        left = np.array([-direction[1],direction[0]])
        points = np.array([[*(pose[:2]+a*direction+b*left),z]
            for a in [.35,.6,.9,1.2] for b in [-.27,0,.27] for z in [.15,.4,.7,.95,1.075]])
        state = checker.grid.evidence_summary(points)
        return points[state['inside'] & ~state['free'] & ~state['occupied']]

    def select(self, checker, pose, probes, visited, gate, allow_diagnostic=True,
               minimum_lateral_baseline_m=0.,localization_model=None,
               diagnostic_translation_limit_m=0.,diagnostic_lateral_baseline_m=0.,
               diagnostic_requires_visible_probe=False,remaining_execution_budget_s=None):
        """Rank views, then certify complete turn/advance/turn paths.

        Visibility is a hypothesis, never a motion certificate. A bounded
        diagnostic view may survive zero predicted gain; its real depth frames
        still have to supply every subsequent free-space proof.
        """
        p = self.settings
        execution_budget=p['one_view_budget_s']
        if remaining_execution_budget_s is not None:
            execution_budget=min(execution_budget,max(0.,remaining_execution_budget_s))
        began = time.monotonic()
        pose = np.asarray(pose,float)
        probes = np.asarray(probes,float).reshape(-1,3)
        fair = p.get('fair_search_across_stopped_frames',False)
        if (self.search_origin is None or np.linalg.norm(pose[:2]-self.search_origin[:2])>.05 or
                abs(wrap(pose[2]-self.search_origin[2]))>.10):
            self.search_origin = pose.copy()
            self.search_attempts = {}
            self.hypothesis_cursor = 0
        context = self.probes(checker,None,pose) if p.get('context_gain_weight',0) else np.empty((0,3))
        all_probes = np.concatenate((probes,context))
        visibility=(potential_volume_visibility if p.get('predict_whole_blocker_volume',False) else potential_visibility)
        initial = visibility(checker.grid,pose,all_probes)
        returns = MeasuredReturnSupport(checker.grid,p) if p.get('measured_return_support',False) else None
        initial_supported = initial & returns.support(pose,all_probes,initial) if returns else initial
        if returns and p.get('require_whole_blocker_return_support',False):
            initial_supported[:len(probes)]=returns.volume_support(pose,probes,initial[:len(probes)])
        direction = probes[:,:2].mean(axis=0)-pose[:2] if len(probes) else np.array([math.cos(pose[2]),math.sin(pose[2])])
        direction = (direction/np.linalg.norm(direction) if np.linalg.norm(direction)>1e-9 else
                     np.array([math.cos(pose[2]),math.sin(pose[2])]))
        lateral = np.array([-direction[1],direction[0]])
        candidates = []
        paths = [([],pose.copy())]
        # Generate hypotheses without clearing or extrapolating any map cell.
        # Safety is checked below, after ranking, including the full prefix.
        starts = [([],pose.copy())]
        for angle in p.get('preturn_angles_rad',[]):
            turn = np.array([0.,math.copysign(.25,angle)])
            duration = abs(angle)/.25
            starts.append(([(turn,duration)],advance(pose,turn,duration)))
        paths.extend(starts[1:])
        for prefix,position in starts:
            for duration in p['translation_durations_s']:
                for rate in p['translation_rates_rad_s']:
                    command = np.array([p['translation_speed_m_s'],rate])
                    paths.append((prefix+[(command,duration)],advance(position,command,duration)))
        seen = set()
        hypotheses=[]
        for prefix,position in paths:
            angles=[0.]+p['angles_rad']
            if len(probes):
                mean=probes.mean(axis=0)
                angles=angles+[wrap(math.atan2(mean[1]-position[1],mean[0]-position[0])-position[2])]
            hypotheses.extend((prefix,position,angle) for angle in angles)
        bounded_generation=p.get('budget_hypothesis_generation',False)
        cursor=(getattr(self,'hypothesis_cursor',0)%len(hypotheses)) if bounded_generation and hypotheses else 0
        hypotheses=hypotheses[cursor:]+hypotheses[:cursor]
        scored=0;generation_truncated=False;considered=0
        for offset,(prefix,position,angle) in enumerate(hypotheses):
            if bounded_generation and scored and (
                    scored>=p.get('maximum_scored_hypotheses',64) or
                    time.monotonic()-began>=p['soft_search_budget_s']*p.get('generation_budget_fraction',.4)):
                generation_truncated=True;break
            considered+=1
            if bounded_generation:self.hypothesis_cursor=(cursor+offset+1)%len(hypotheses)
            if not prefix and not angle:
                continue
            q = position.copy()
            q[2] = wrap(q[2]+angle)
            if abs((q[:2]-pose[:2])@lateral)+1e-10 < minimum_lateral_baseline_m:
                continue
            if any(np.linalg.norm(q[:2]-old[:2]) < p['deduplicate_translation_m'] and
                   abs(wrap(q[2]-old[2])) < p['deduplicate_yaw_rad'] for old in visited):
                continue
            commands = list(prefix)
            if angle:
                commands.append((np.array([0.,math.copysign(.25,angle)]),abs(angle)/.25))
            merged = []
            for command,duration in commands:
                if merged and np.array_equal(command,merged[-1][0]):
                    merged[-1] = (command,merged[-1][1]+duration)
                else:
                    merged.append((command,duration))
            commands = merged
            # Different approaches to the same final pose can have
            # different sweep validity. Deduplicate the whole path.
            key = tuple((float(c[0]),float(c[1]),float(t)) for c,t in commands)
            if key in seen:
                continue
            duration = sum(t for _,t in commands)
            expected_execution=duration*p.get('execution_time_scale',1.)+p['hold_s']+p.get('execution_reserve_s',0)
            if expected_execution > execution_budget:
                continue
            seen.add(key)
            scored+=1
            visible = visibility(checker.grid,q,all_probes)
            new = visible & ~initial
            supported = visible & returns.support(q,all_probes,visible) if returns else visible
            if returns and p.get('require_whole_blocker_return_support',False):
                supported[:len(probes)]=returns.volume_support(q,probes,visible[:len(probes)])
            newly_supported = supported & ~initial_supported
            gains = newly_supported.astype(float)+.1*supported
            if returns:
                # Frustum-only predictions remain hypotheses, but a new
                # ray to an actually measured background return ranks much
                # higher than repeatedly pointing at invalid/far depth.
                gains += .01*visible+.05*(new & ~supported)
            blocker_gain = float(gains[:len(probes)].sum())
            context_gain = p.get('context_gain_weight',0)*float(gains[len(probes):].sum())
            gain = blocker_gain+context_gain
            informative=gain>0
            if p.get('critical_blocker_gain_required',False):
                # Frustum-only and context scores can rank exploration,
                # but cannot turn it into a route-recovery observation.
                critical=supported[:len(probes)]
                blocker_gain=float(critical.sum())
                gain=blocker_gain+context_gain
                informative=blocker_gain >= p.get('minimum_critical_samples',1)
            if not informative and not allow_diagnostic:
                continue
            # Prefer informative views over diagnostics regardless of cost.
            # Zero-gain diagnostics use substantial new angles, not repeated
            # nearly identical stationary poses.
            lateral_baseline=abs((q[:2]-pose[:2])@lateral)
            bounded_lateral=bool(diagnostic_translation_limit_m and diagnostic_lateral_baseline_m and
                lateral_baseline+1e-9>=diagnostic_lateral_baseline_m and
                sum(abs(c[0])*t for c,t in commands)<=diagnostic_translation_limit_m+1e-9)
            if not informative and diagnostic_requires_visible_probe and not visible[:len(probes)].any():continue
            if not informative and ((not bounded_lateral and abs(wrap(q[2]-pose[2])) < p.get('diagnostic_minimum_yaw_rad',.24)) or
                    any(np.linalg.norm(q[:2]-old[:2]) < .08 and
                        abs(wrap(q[2]-old[2])) < .25 for old in visited)):
                continue
            if not informative and p.get('critical_blocker_gain_required',False) and any(c[0]>0 for c,t in commands):
                distance=sum(abs(c[0])*t for c,t in commands)
                baseline=abs((q[:2]-pose[:2])@lateral)
                # Only an explicitly bounded diagnostic may translate
                # without predicted critical gain. This is exploration,
                # never predicted freedom or an informative-view claim.
                if (not diagnostic_translation_limit_m or distance>diagnostic_translation_limit_m+1e-9 or
                        baseline+1e-9<diagnostic_lateral_baseline_m):continue
            if not informative and diagnostic_lateral_baseline_m and (
                    abs((q[:2]-pose[:2])@lateral)+1e-9<diagnostic_lateral_baseline_m):continue
            score = gain-.2*duration-.5*np.linalg.norm(q[:2]-pose[:2])
            candidates.append((informative,score,q,commands,gain,blocker_gain,context_gain))
        stats = dict(hypotheses=len(candidates),checked=0,geometric_rejections=0,
                     lease_rejections=0,safe_zero_gain=0,selected=False,budget_exhausted=False,
                     shared_prefix_pruned=0,edge_queries=0,fallback_prechecks=0)
        stats['execution_budget_s']=execution_budget
        stats.update(scored_hypotheses=scored,considered_hypotheses=considered,
            generation_truncated=generation_truncated,hypothesis_cursor=getattr(self,'hypothesis_cursor',0),
            generation_elapsed_wall_s=time.monotonic()-began)
        stats['localization_prediction_rejections'] = 0
        stats['localization_model_available'] = localization_model is not None and localization_model.available
        stats['measured_background_cloud_points'] = 0 if returns is None else len(returns.cloud)
        stats['measured_background_sources'] = 0 if returns is None else returns.sources
        self.last_search = stats
        def attempt_key(commands):
            # Ranking history only: every retry is independently certified on
            # its CURRENT map. Quantization never caches a motion certificate.
            return tuple((round(float(c[0]),3),round(float(c[1]),3),round(float(t),1)) for c,t in commands)
        considered_in_this_search = set()
        def mark_attempt(commands):
            key = attempt_key(commands)
            if fair and key not in considered_in_this_search:
                self.search_attempts[key] = self.search_attempts.get(key,0)+1
                considered_in_this_search.add(key)
        ordered = sorted(candidates,key=lambda item:(not item[0],
            self.search_attempts.get(attempt_key(item[3]),0) if fair else 0,-item[1]))
        stats['fair_search_order_only'] = fair
        stats['previously_considered_hypotheses'] = len(self.search_attempts) if fair else 0
        failed_prefixes,edges,evaluated,gates = set(),{},{},{}
        edge_reasons,preparations = {},[]

        def path_key(commands):
            return tuple((float(c[0]),float(c[1]),float(t)) for c,t in commands)

        def known_failure(candidate):
            key = path_key(candidate[3])
            return any(key[:i] in failed_prefixes for i in range(1,len(key)+1))

        def localization_supported(commands):
            if localization_model is None or not localization_model.available:
                return True
            support = localization_model.path_support(pose,commands)
            if support<localization_model.settings['minimum_support']:
                stats['localization_prediction_rejections'] += 1
                return False
            return True

        def certify(candidate):
            informative,_,q,commands,_,_,_ = candidate
            key = path_key(commands)
            if key in evaluated:
                return evaluated[key]
            mark_attempt(commands)
            stats['checked'] += 1
            cursor = pose.copy()
            for index,(command,duration) in enumerate(commands):
                edge = (*map(float,cursor),float(command[0]),float(command[1]),float(duration))
                if edge not in edges:
                    stats['edge_queries'] += 1
                    edges[edge] = checker.motion(cursor,command,duration)
                    edge_reasons[edge] = getattr(checker,'last_reason',None)
                if not edges[edge]:
                    # A translated, fully measured prefix can stop and acquire
                    # depth before retrying an unproved FINAL turn. The failed
                    # edge is never included in the executable commands.
                    prefix = commands[:index]
                    baseline = abs((cursor[:2]-pose[:2])@lateral)
                    if (informative and prefix and any(c[0]>0 for c,t in prefix) and
                            baseline >= max(p.get('preparatory_minimum_baseline_m',.12),minimum_lateral_baseline_m) and
                            edge_reasons[edge]=='unobserved_new_3d_body_volume'):
                        first = tuple(map(float,prefix[0][0]))
                        if first not in gates:
                            gates[first] = gate(pose,prefix[0][0])
                        if gates[first] and localization_supported(prefix):
                            preparations.append((candidate,cursor.copy(),list(prefix)))
                    failed_prefixes.add(key[:index+1])
                    stats['geometric_rejections'] += 1
                    evaluated[key] = False
                    return False
                cursor = advance(cursor,command,duration)
            if not localization_supported(commands):
                evaluated[key] = False
                return False
            first = tuple(map(float,commands[0][0]))
            if first not in gates:
                gates[first] = gate(pose,commands[0][0])
            if not gates[first]:
                stats['lease_rejections'] += 1
                evaluated[key] = False
                return False
            if not informative:
                stats['safe_zero_gain'] += 1
            evaluated[key] = True
            return True

        def finish(candidate,preparation=None):
            informative,_,q,commands,gain,blocker_gain,context_gain = candidate
            ultimate = q.copy()
            if preparation is not None:
                q,commands = preparation
                discount = p.get('preparatory_gain_discount',.5)
                gain,blocker_gain,context_gain = [discount*x for x in (gain,blocker_gain,context_gain)]
            stats.update(selected=True,diagnostic_only=not informative,
                         selected_preparatory_prefix=preparation is not None,
                         elapsed_wall_s=time.monotonic()-began)
            return dict(pose=q.tolist(),commands=[dict(vw=c.tolist(),duration_s=float(t)) for c,t in commands],
                        predicted_gain=gain,predicted_blocker_gain=blocker_gain,
                        predicted_context_gain=context_gain,diagnostic_only=not informative,
                        expected_execution_s=sum(t for _,t in commands)*p.get('execution_time_scale',1.)+
                            p['hold_s']+p.get('execution_reserve_s',0),
                        probes=probes.tolist(),context_probes=context.tolist(),
                        map_revision=checker.grid.revision,mode='move',edge=0,
                        preparatory=preparation is not None,
                        ultimate_hypothesis_pose=ultimate.tolist(),
                        ultimate_view_certified=preparation is None,
                        predicted_localization_support=(localization_model.path_support(pose,commands)
                            if localization_model is not None and localization_model.available else None),
                        localization_support_is_prediction_only=True)

        def choose(candidate=None):
            best = max(preparations,key=lambda item:item[0][4],default=None)
            # After a real view failed, a complete certified lateral view is
            # executable now. An attractive but unproved final turn is only
            # an intent; it must not displace that bounded diagnostic.
            if (candidate is not None and not candidate[0] and
                    minimum_lateral_baseline_m>0 and
                    p.get('prefer_complete_lateral_diagnostic',False)):
                return finish(candidate)
            if best is not None and (candidate is None or
                    best[0][4]*p.get('preparatory_gain_discount',.5)>candidate[4]):
                return finish(best[0],(best[1],best[2]))
            return None if candidate is None else finish(candidate)

        # Large positive predictions may all share one impossible departure.
        # Reserve checks for both informative and zero-gain simple turns so a
        # flood of such hypotheses cannot starve a certified bounded fallback.
        simple = [item for item in ordered if all(c[0]==0 for c,t in item[3])]
        preflight = ([item for item in simple if item[0]][:2]+
                     [item for item in simple if not item[0]][:2])
        # A required lateral baseline excludes every pure turn. Reserve part
        # of the same four-check allowance for bounded lateral diagnostics,
        # rather than letting expensive informative hypotheses consume it.
        if (minimum_lateral_baseline_m>0 and diagnostic_translation_limit_m and
                diagnostic_lateral_baseline_m):
            limit=min(4-len(preflight),p.get('reserve_bounded_lateral_diagnostic_checks',0))
            preflight.extend([item for item in ordered if not item[0]][:max(0,limit)])
        fallback = None
        for candidate in preflight:
            if stats['checked'] >= min(4,p.get('maximum_path_checks',96)):
                break
            stats['fallback_prechecks'] += 1
            if certify(candidate) and (fallback is None or
                    (candidate[0],candidate[1])>(fallback[0],fallback[1])):
                fallback = candidate
        for candidate in ordered:
            if known_failure(candidate):
                stats['shared_prefix_pruned'] += 1
                mark_attempt(candidate[3])
                continue
            if path_key(candidate[3]) in evaluated and evaluated[path_key(candidate[3])]:
                return choose(candidate)
            if stats['checked'] and (stats['checked'] >= p.get('maximum_path_checks',96) or
                    time.monotonic()-began >= p.get('soft_search_budget_s',3.)):
                stats['budget_exhausted'] = True
                break
            if certify(candidate):
                return choose(candidate)
        if fallback is not None:
            stats['used_reserved_fallback'] = True
            return choose(fallback)
        if preparations:
            return choose()
        stats.update(elapsed_wall_s=time.monotonic()-began,
                     reason='search_budget_exhausted' if stats['budget_exhausted'] else
                     'no_certified_and_predicted_trackable_candidate_in_bounded_search' if stats['localization_prediction_rejections'] else
                     'no_positive_prediction' if not candidates and not allow_diagnostic else
                     'no_certified_candidate_in_bounded_search')
        return None


class MeasuredReturnSupport:
    """Full-height measured return cloud for ranking views, never free evidence.

    The navigation collision band ends at 1.15 m. Retained original depth also
    contains higher wall returns: these can predict whether a ray beyond an
    unknown body sample would yield a valid depth within the camera range.
    """
    def __init__(self, grid, settings):
        self.grid,self.settings = grid,settings
        selected = [source for source in grid.archive if
            grid.time-source[0] <= grid.dev['static_memory_max_s'] and
            grid.pose_budget-source[1] <= grid.dev['static_pose_budget_m']]
        if len(selected)>settings.get('return_source_limit',64):
            selected = [selected[i] for i in np.linspace(0,len(selected)-1,
                settings.get('return_source_limit',64),dtype=int)]
        points = []
        self.sources = len(selected)
        for timestamp,budget,sequence,camera_from_map,depth in selected:
            optical = project_depth(depth,grid.camera,stride=settings.get('return_pixel_stride',8))
            if len(optical):
                points.append(transform(optical,np.linalg.inv(camera_from_map)))
        cloud = np.concatenate(points) if points else np.empty((0,3))
        if len(cloud):
            _,indices = np.unique(np.floor(cloud/settings.get('return_cloud_voxel_m',.05)).astype(np.int64),
                                  axis=0,return_index=True)
            cloud = cloud[indices]
        self.cloud = cloud
        self.tree = cKDTree(cloud) if len(cloud) else None

    def volume_support(self,pose,points,visible):
        """A nearby return along the centre ray cannot cover an entire box.

        This ranks only hypotheses; fresh measured depth still has to prove
        the volume. Context retains its separate, weaker centre-ray score.
        """
        radius=self.settings['blocker_return_support_radius_m']
        result=self.support(pose,points,visible,radius_m=radius)&visible
        ids=np.flatnonzero(result)
        if len(ids):
            corners=volume_corners(self.grid,np.asarray(points)[ids]).reshape(-1,3)
            corner_visible=potential_visibility(self.grid,pose,corners)
            supported=self.support(pose,corners,corner_visible,radius_m=radius)&corner_visible
            result[ids]=supported.reshape(len(ids),8).all(axis=1)
        return result

    def support(self, pose, points, visible, radius_m=None):
        result = np.zeros(len(points),bool)
        if self.tree is None or not np.asarray(visible).any():
            return result
        camera = pose_matrix(pose)@base_from_optical(self.grid.camera)
        ids = np.flatnonzero(visible)
        vector = np.asarray(points)[ids]-camera[:3,3]
        length = np.linalg.norm(vector,axis=1)
        optical = transform(np.asarray(points)[ids],np.linalg.inv(camera))
        maximum = length*self.grid.p['integration_max_depth_m']/np.maximum(optical[:,2],1e-9)
        minimum = length+.1
        valid = ((maximum>minimum) & np.isfinite(maximum) &
                 (optical[:,2]>=self.grid.camera['depth_min_m']) &
                 (optical[:,2]<=self.grid.p['integration_max_depth_m']))
        if not valid.any():
            return result
        ids,vector,length = ids[valid],vector[valid],length[valid]
        minimum,maximum = minimum[valid],maximum[valid]
        steps = max(2,int(np.ceil((maximum-minimum).max()/self.settings.get('return_ray_step_m',.05)))+1)
        distance = minimum[None,:]+np.linspace(0,1,steps)[:,None]*(maximum-minimum)[None,:]
        rays = camera[:3,3]+distance[:,:,None]*vector[None,:,:]/length[None,:,None]
        nearest,_ = self.tree.query(rays.reshape(-1,3),k=1,
            distance_upper_bound=self.settings.get('return_support_radius_m',.09) if radius_m is None else radius_m)
        result[ids] = np.isfinite(nearest).reshape(steps,len(ids)).any(axis=0)
        return result
