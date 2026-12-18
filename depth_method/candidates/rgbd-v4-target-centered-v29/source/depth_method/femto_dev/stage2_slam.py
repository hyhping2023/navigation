"""RGB-D keyframe graph SLAM for a rigid camera on a level, planar mobile base.

The front end remains metric native RGB-D odometry. Loop constraints require
independent feature AND measured-depth agreement. Navigation stays in continuous
odometry coordinates; corrected keyframe geometry is re-expressed in that frame.
This is a planar graph with 3D observations, not a six-DOF or RTAB-Map backend.
"""
from dataclasses import dataclass
import math
import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree

from .three_stage import NativeMotionOdometry, robust_planar_fit
from .navigation import depth_surface_samples
from rgbdnav.odometry import Tracking
from rgbdnav.planning import wrap


def compose(a, b):
    a, b = np.asarray(a), np.asarray(b)
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([a[0]+c*b[0]-s*b[1], a[1]+s*b[0]+c*b[1], wrap(a[2]+b[2])])


def inverse(q):
    c, s = math.cos(q[2]), math.sin(q[2])
    return np.array([-c*q[0]-s*q[1], s*q[0]-c*q[1], -q[2]])


def relative(a, b):
    return compose(inverse(a), b)


def move_points(points, q):
    out = np.asarray(points, float).copy()
    c, s = math.cos(q[2]), math.sin(q[2])
    out[..., :2] = out[..., :2] @ np.array([[c, s], [-s, c]]) + q[:2]
    return out


@dataclass
class Keyframe:
    sequence: int
    time_s: float
    odom_pose: np.ndarray
    map_pose: np.ndarray
    points: np.ndarray
    descriptors: np.ndarray | None
    cloud: np.ndarray
    normals: np.ndarray


class PoseGraph:
    def __init__(self, settings):
        self.settings = settings
        self.nodes = []
        self.edges = []
        self.revision = 0
        self.accepted_loops = 0
        self.rejected_loops = 0
        self.last_optimization = None

    def add_node(self, pose):
        self.nodes.append(np.asarray(pose, float).copy())
        return len(self.nodes)-1

    def add_edge(self, old, new, measurement, loop=False):
        if not 0 <= old < new < len(self.nodes):
            raise ValueError('Graph edges must join existing, distinct keyframes')
        prefix = 'loop' if loop else 'odometry'
        sigma = np.array([self.settings[prefix+'_sigma_xy_m']]*2 +
                         [self.settings[prefix+'_sigma_yaw_rad']])
        self.edges.append((old, new, np.asarray(measurement, float).copy(), sigma, loop))

    def optimize(self):
        if len(self.nodes) < 2 or not self.edges:
            return False
        before = np.asarray(self.nodes).copy()

        def unpack(x):
            return np.vstack((before[0], x.reshape(-1, 3)))

        def residual(x):
            poses = unpack(x)
            return np.concatenate([relative(z, relative(poses[i], poses[j]))/sigma
                                   for i, j, z, sigma, _ in self.edges])

        sparsity = lil_matrix((3*len(self.edges), 3*(len(before)-1)), dtype=int)
        for row, (i, j, _, _, _) in enumerate(self.edges):
            for index in (i, j):
                if index:
                    sparsity[3*row:3*row+3, 3*(index-1):3*index] = 1
        x0 = before[1:].ravel()
        fit = least_squares(residual, x0, jac_sparsity=sparsity.tocsr(),
                            loss='huber', f_scale=1.5, max_nfev=80,
                            ftol=1e-7, xtol=1e-7, gtol=1e-7)
        after = unpack(fit.x)
        errors = residual(fit.x).reshape(-1, 3)
        limit = self.settings['maximum_graph_edge_error_sigma']
        accepted = (fit.success and np.isfinite(after).all() and
                    np.max(np.linalg.norm(errors, axis=1)) <= limit and
                    np.linalg.norm(residual(fit.x)) <= np.linalg.norm(residual(x0))+1e-7)
        self.last_optimization = dict(accepted=bool(accepted),
            residual_before=float(np.linalg.norm(residual(x0))),
            residual_after=float(np.linalg.norm(residual(fit.x))),
            maximum_edge_error_sigma=float(np.max(np.linalg.norm(errors, axis=1))))
        if accepted:
            self.nodes = [q.copy() for q in after]
            self.revision += 1
        return bool(accepted)


def verified_registration(old, current, settings):
    """Return old_from_current after descriptor, 3D spread and depth checks."""
    if old.descriptors is None or current.descriptors is None:
        return None
    if min(len(old.descriptors), len(current.descriptors)) < settings['minimum_matches']:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    forward = matcher.knnMatch(old.descriptors, current.descriptors, k=2)
    backward = matcher.knnMatch(current.descriptors, old.descriptors, k=2)
    reverse = {a.queryIdx: a.trainIdx for pair in backward if len(pair) == 2
               for a, b in [pair] if a.distance < .65*b.distance}
    matches = [a for pair in forward if len(pair) == 2 for a, b in [pair]
               if a.distance < .65*b.distance and reverse.get(a.trainIdx) == a.queryIdx]
    if len(matches) < settings['minimum_matches']:
        return None
    source = old.points[[m.queryIdx for m in matches]]
    target = current.points[[m.trainIdx for m in matches]]
    fit = robust_planar_fit(source, target, current.sequence)
    if fit is None:
        return None
    rotation, translation, count, error = fit
    predicted = source.copy()
    predicted[:, :2] = source[:, :2] @ rotation.T + translation
    selected = np.linalg.norm(predicted-target, axis=1) < .04
    if (count < settings['minimum_matches'] or
            selected.mean() < settings['minimum_inlier_ratio'] or
            error > settings['maximum_feature_residual_m'] or
            np.linalg.norm(np.ptp(source[selected, :2], axis=0)) < settings['minimum_feature_extent_m']):
        return None
    if min(len(old.cloud), len(current.cloud)) < 50:
        return None
    cloud = old.cloud.copy()
    cloud[:, :2] = cloud[:, :2] @ rotation.T + translation
    distance, ids = cKDTree(current.cloud).query(cloud, workers=1)
    overlap = distance < .07
    if overlap.mean() < settings['minimum_depth_overlap']:
        return None
    residual = np.abs(((cloud-current.cloud[ids])*current.normals[ids]).sum(axis=1))
    depth_error = float(np.median(residual[overlap]))
    if depth_error > settings['maximum_depth_residual_m']:
        return None
    current_from_old = np.array([*translation, math.atan2(rotation[1, 0], rotation[0, 0])])
    return inverse(current_from_old), dict(matches=len(matches), inliers=int(selected.sum()),
        feature_residual_m=float(error), depth_overlap=float(overlap.mean()), depth_residual_m=depth_error)


class KeyframeSLAM(NativeMotionOdometry):
    def __init__(self, config, adapter):
        super().__init__(config, adapter)
        self.settings = config['development']['stage2_navigation']['slam']
        self.allow_stationary_depth_origin=self.settings.get('stationary_depth_origin_enabled',False)
        self.allow_stationary_rgb_yaw=self.settings.get('stationary_rgb_yaw_enabled',False)
        self.allow_navigation_pivot=self.settings.get('stationary_pivot_during_navigation_enabled',False)
        self.graph = PoseGraph(self.settings)
        self.keyframes = []
        self.map_from_odom = np.zeros(3)
        self.correction_revision = 0
        self.relocalized = False
        self.last_loop = None
        self.loss_since = None
        self.localization_required = False
        self.suspend_loop_closure = False
        self.deferred_loop_queries = 0
        self.local_quality = dict(status='disabled',covariance_calibrated=False,
                                  covariance_authorizes_free_space=False)
        self.last_local_refinement_s = -math.inf
        self.allow_local_graph_optimization=False
        self.local_graph_optimizations=0
        self.local_graph_rejections=0
        self.local_graph_constraints=0
        self.insufficient_excursion_loop_candidates=0
        self.redundant_normal_loop_candidates=0

    def _local_keyframe_constraints(self,current,new_id):
        p=self.settings.get('local_graph',{})
        if not p.get('enabled',False) or not self.allow_local_graph_optimization or self.stationary_rotation:return
        added=[]
        for old_id in range(new_id-2,-1,-1):
            old=self.keyframes[old_id]
            if current.time_s-old.time_s>p.get('maximum_age_s',20.):break
            delta=relative(self.graph.nodes[old_id],self.graph.nodes[new_id])
            if np.linalg.norm(delta[:2])>1.5 or abs(delta[2])>.8:continue
            fit=verified_registration(old,current,self.settings)
            if fit is None:continue
            measurement,detail=fit
            innovation=relative(delta,measurement)
            if np.linalg.norm(innovation[:2])>.08 or abs(innovation[2])>.08:continue
            self.graph.add_edge(old_id,new_id,measurement)
            added.append((old_id,new_id))
            if len(added)>=p.get('maximum_constraints',4):break
        if not added:return
        if self.graph.optimize():
            self.map_from_odom=compose(self.graph.nodes[new_id],inverse(current.odom_pose))
            self.correction_revision+=1;self.local_graph_optimizations+=1;self.local_graph_constraints+=len(added)
        else:
            self.graph.edges=[edge for edge in self.graph.edges if (edge[0],edge[1]) not in added or edge[4]]
            self.local_graph_rejections+=1

    def _refine_current_from_keyframes(self,frame,result):
        """Bounded multi-keyframe measured registration in the odometry frame.

        This refines the current pose, without moving the fixed start or
        promoting a nominal covariance into a collision certificate.
        """
        p=self.settings.get('local_refinement',{})
        if not p.get('enabled',False) or self.stationary_rotation:
            return result
        if frame.time_s-self.last_local_refinement_s < p.get('interval_s',.4):return result
        self.last_local_refinement_s=frame.time_s
        current=self._capture(frame);proposals=[];details=[];anchors=[]
        for index in range(len(self.keyframes)-1,-1,-1):
            old=self.keyframes[index]
            if frame.time_s-old.time_s>p.get('maximum_age_s',8.):break
            old_pose=self.source_pose(index,old.odom_pose)
            delta=relative(old_pose,self.pose)
            if np.linalg.norm(delta[:2])>1. or abs(delta[2])>.8:continue
            fit=verified_registration(old,current,self.settings)
            if fit is None:continue
            measurement,detail=fit
            proposals.append(compose(old_pose,measurement));details.append(detail);anchors.append(index)
            if len(proposals)>=p.get('maximum_constraints',3):break
        self.local_quality=dict(status='insufficient_measured_constraints',constraints=len(proposals),
            anchor_ids=anchors,covariance_calibrated=False,covariance_authorizes_free_space=False,
            source_time_s=frame.time_s)
        if len(proposals)<2:return result
        proposals=np.asarray(proposals)
        separation=max(np.linalg.norm(relative(self.keyframes[i].odom_pose,self.keyframes[j].odom_pose)[:2])+
            .2*abs(relative(self.keyframes[i].odom_pose,self.keyframes[j].odom_pose)[2])
            for i in anchors for j in anchors)
        if separation<p.get('minimum_anchor_separation_m',.04):
            self.local_quality['status']='insufficient_anchor_baseline';return result
        seed=self.pose.copy()
        def residual(q):
            return np.concatenate([relative(z,q)/np.array([.015,.015,.015]) for z in proposals])
        fit=least_squares(residual,seed,loss='huber',f_scale=1.,max_nfev=25)
        innovation=relative(seed,fit.x)
        spread=np.asarray([relative(fit.x,q) for q in proposals])
        consistent=(fit.success and np.isfinite(fit.x).all() and
            np.linalg.norm(innovation[:2])<=p.get('maximum_correction_m',.025) and
            abs(innovation[2])<=p.get('maximum_correction_yaw_rad',.04) and
            np.linalg.norm(spread[:,:2],axis=1).max()<=p.get('maximum_consensus_spread_m',.02) and
            abs(spread[:,2]).max()<=p.get('maximum_consensus_yaw_rad',.03))
        self.local_quality.update(status='measured_multikeyframe_refined' if consistent else 'inconsistent_constraints_rejected',
            correction_se2=innovation.tolist(),maximum_consensus_translation_m=float(np.linalg.norm(spread[:,:2],axis=1).max()),
            maximum_consensus_yaw_rad=float(abs(spread[:,2]).max()),
            approximate_covariance=np.linalg.pinv(fit.jac.T@fit.jac).tolist(),
            registration_details=details)
        if not consistent:return result
        self.pose=np.array([fit.x[0],fit.x[1],wrap(fit.x[2])])
        # The reference consists of this same measured current frame. Rebase
        # its pose after refinement; do not synthesize pixels or depth.
        reference=self.native_reference
        if reference is not None:self.native_reference=(*reference[:3],self.pose.copy())
        return Tracking(self.pose.copy(),True,result.inliers,result.reason+'_multikeyframe',result.depth_residual_m)

    @property
    def anchor_id(self):
        return max(0, len(self.keyframes)-1)

    def source_pose(self, anchor_id, odom_pose):
        if not self.keyframes:
            return np.asarray(odom_pose).copy()
        keyframe = self.keyframes[anchor_id]
        map_pose = compose(self.graph.nodes[anchor_id], relative(keyframe.odom_pose, odom_pose))
        return compose(inverse(self.map_from_odom), map_pose)

    def fixed_start_pose(self):
        return self.source_pose(0, self.keyframes[0].odom_pose) if self.keyframes else np.zeros(3)

    def _capture(self, frame, points=None, descriptors=None):
        if points is None:
            points, descriptors = self.native_features()
        cloud, normals = depth_surface_samples(frame.depth_m, self.camera, self.extrinsic, stride=8)
        return Keyframe(frame.sequence, frame.time_s, self.pose.copy(),
                        compose(self.map_from_odom, self.pose), points.copy(),
                        None if descriptors is None else descriptors.copy(), cloud, normals)

    def _candidates(self, current, relocalizing=False):
        candidates = []
        for index, old in enumerate(self.keyframes):
            if not relocalizing:
                if len(self.keyframes)-index < self.settings['loop_min_separation']:
                    continue
                if current.time_s-old.time_s < self.settings['loop_min_age_s']:
                    continue
                minimum_translation=self.settings.get('minimum_loop_excursion_m',0.)
                minimum_yaw=self.settings.get('minimum_loop_excursion_rad',0.)
                if minimum_translation or minimum_yaw:
                    path=np.asarray([k.odom_pose for k in self.keyframes[index:]]+[current.odom_pose])
                    moved=float(np.linalg.norm(path[:,:2]-old.odom_pose[:2],axis=1).max())
                    angles=path[:,2]-old.odom_pose[2]
                    turned=float(np.abs(np.arctan2(np.sin(angles),np.cos(angles))).max())
                    if moved<minimum_translation and turned<minimum_yaw:
                        self.insufficient_excursion_loop_candidates+=1
                        continue
                delta = relative(self.graph.nodes[index], current.map_pose)
                if (np.linalg.norm(delta[:2]) > self.settings['loop_search_radius_m'] or
                        abs(delta[2]) > self.settings['loop_search_yaw_rad']):
                    continue
            if old.descriptors is not None and current.descriptors is not None:
                # A cheap, bounded descriptor score only selects hypotheses.
                matches = self.matcher.match(old.descriptors[::4], current.descriptors)
                score = sum(m.distance < 45 for m in matches)
                candidates.append((score, index))
        return [i for _, i in sorted(candidates, reverse=True)[:self.settings['loop_candidates']]]

    def _try_loop(self, current, new_id):
        if self.suspend_loop_closure:
            # Continue measured odometry and keyframes. Optional normal loop
            # queries resume after observation motion; loss recovery below is
            # never disabled by this flag.
            self.deferred_loop_queries += 1
            return False
        for old_id in self._candidates(current):
            fit = verified_registration(self.keyframes[old_id], current, self.settings)
            if fit is None:
                continue
            measurement, details = fit
            expected = relative(self.graph.nodes[old_id], self.graph.nodes[new_id])
            innovation = relative(expected, measurement)
            if (np.linalg.norm(innovation[:2])<self.settings.get('minimum_normal_loop_innovation_m',0.) and
                    abs(innovation[2])<self.settings.get('minimum_normal_loop_innovation_rad',0.)):
                self.redundant_normal_loop_candidates+=1
                continue
            if (np.linalg.norm(innovation[:2]) > self.settings['maximum_loop_translation_innovation_m'] or
                    abs(innovation[2]) > self.settings['maximum_loop_yaw_innovation_rad']):
                self.graph.rejected_loops += 1
                continue
            self.graph.add_edge(old_id, new_id, measurement, loop=True)
            if not self.graph.optimize():
                self.graph.edges.pop()
                self.graph.rejected_loops += 1
                continue
            self.graph.accepted_loops += 1
            self.map_from_odom = compose(self.graph.nodes[new_id], inverse(current.odom_pose))
            self.correction_revision += 1
            self.last_loop = dict(old_keyframe=old_id, new_keyframe=new_id, **details)
            return True
        return False

    def step(self, frame):
        self.relocalized = False
        self.aligned_frame_current=frame
        if self.localization_required:
            # A reopened graph supplies hypotheses, never a current robot pose.
            self.aligned_depth_current = frame.depth_m
            if frame.time_s <= self.last_time or frame.sequence <= self.last_sequence:
                raise ValueError('Noncausal relocalization frame')
            self.last_time,self.last_sequence = frame.time_s,frame.sequence
            if self.loss_since is None:
                self.loss_since = frame.time_s
            current = self._capture(frame)
            for old_id in self._candidates(current,relocalizing=True):
                fit = verified_registration(self.keyframes[old_id],current,self.settings)
                if fit is None:
                    continue
                measurement,details = fit
                map_pose = compose(self.graph.nodes[old_id],measurement)
                self.pose = np.zeros(3)
                self.map_from_odom = map_pose
                current.odom_pose = self.pose.copy()
                current.map_pose = map_pose.copy()
                new_id = self.graph.add_node(map_pose)
                self.graph.add_edge(old_id,new_id,measurement,loop=True)
                self.keyframes.append(current)
                points,desc = self.native_features()
                self.store_reference(points,desc,frame.time_s,self.feature_pixels)
                self.reference = None
                self.localization_required = False
                self.relocalized = True
                self.loss_since = None
                self.correction_revision += 1
                return Tracking(self.pose.copy(),True,details['inliers'],'saved_graph_rgbd_relocalized',details['depth_residual_m'])
            return Tracking(self.pose.copy(),False,0,'saved_graph_requires_measured_relocalization')
        result = super().step(frame)
        if not result.tracked:
            if self.loss_since is None:
                self.loss_since = frame.time_s
            # An explicitly pending motion proposal must finish the bounded
            # stopped RGB-D recovery, not bypass it through another matcher.
            if getattr(self,'motion_recovery_pending',False):
                return result
            current = self._capture(frame)
            for old_id in self._candidates(current, relocalizing=True):
                fit = verified_registration(self.keyframes[old_id], current, self.settings)
                if fit is None:
                    continue
                measurement, details = fit
                map_pose = compose(self.graph.nodes[old_id], measurement)
                self.pose = compose(inverse(self.map_from_odom), map_pose)
                points, desc = self.native_features()
                self.store_reference(points, desc, frame.time_s, self.feature_pixels)
                self.reference = None
                self.relocalized = True
                self.loss_since = None
                return Tracking(self.pose.copy(), True, details['inliers'], 'keyframe_rgbd_relocalized',
                                details['depth_residual_m'])
            return result
        self.loss_since = None
        result=self._refine_current_from_keyframes(frame,result)
        create = not self.keyframes
        if self.keyframes:
            delta = relative(self.keyframes[-1].odom_pose, self.pose)
            create = (np.linalg.norm(delta[:2]) >= self.settings['keyframe_translation_m'] or
                      abs(delta[2]) >= self.settings['keyframe_yaw_rad'] or
                      frame.time_s-self.keyframes[-1].time_s >= self.settings['keyframe_interval_s'])
        if create and len(self.keyframes) < self.settings['maximum_keyframes']:
            current = self._capture(frame)
            new_id = self.graph.add_node(current.map_pose)
            if self.keyframes:
                self.graph.add_edge(new_id-1, new_id,
                    relative(self.keyframes[-1].odom_pose, current.odom_pose))
            if new_id:
                self._try_loop(current, new_id)
                self._local_keyframe_constraints(current,new_id)
            self.keyframes.append(current)
        return result

    def diagnostics(self):
        return dict(backend=self.settings['backend'], motion_model='SE2_level_floor',
            observation_geometry='native_metric_3d_depth', keyframes=len(self.keyframes),
            graph_edges=len(self.graph.edges), accepted_loops=self.graph.accepted_loops,
            rejected_loops=self.graph.rejected_loops, correction_revision=self.correction_revision,
            map_from_odom=self.map_from_odom.tolist(), last_loop=self.last_loop,
            last_optimization=self.graph.last_optimization, relocalized=self.relocalized,
            localization_required=self.localization_required,
            normal_loop_queries_suspended=self.suspend_loop_closure,
            deferred_normal_loop_queries=self.deferred_loop_queries,
            local_registration_quality=self.local_quality,
            frontend_quality=self.frontend_quality,
            stationary_yaw_registration=dict(self.stationary_yaw_diagnostic),
            local_graph_optimizations=self.local_graph_optimizations,
            local_graph_rejections=self.local_graph_rejections,local_graph_constraints=self.local_graph_constraints,
            insufficient_excursion_loop_candidates=self.insufficient_excursion_loop_candidates,
            redundant_normal_loop_candidates=self.redundant_normal_loop_candidates,
            keyframe_map_poses=np.asarray(self.graph.nodes).reshape(-1,3).tolist(),
            keyframe_odom_poses=np.asarray([k.odom_pose for k in self.keyframes]).reshape(-1,3).tolist())

    def save(self, path):
        arrays = dict(odom_poses=np.asarray([k.odom_pose for k in self.keyframes]),
            map_poses=np.asarray(self.graph.nodes), map_from_odom=self.map_from_odom,
            sequences=np.asarray([k.sequence for k in self.keyframes]),
            times=np.asarray([k.time_s for k in self.keyframes]),
            edge_ids=np.asarray([[i,j] for i,j,_,_,_ in self.graph.edges],dtype=np.int32).reshape(-1,2),
            edge_measurements=np.asarray([z for _,_,z,_,_ in self.graph.edges]).reshape(-1,3),
            edge_sigmas=np.asarray([s for _,_,_,s,_ in self.graph.edges]).reshape(-1,3),
            edge_loops=np.asarray([loop for *_,loop in self.graph.edges],bool))
        for i, keyframe in enumerate(self.keyframes):
            arrays[f'points_{i}'] = keyframe.points
            arrays[f'descriptors_{i}'] = (np.empty((0,32), np.uint8) if keyframe.descriptors is None
                                        else keyframe.descriptors)
            arrays[f'cloud_{i}'] = keyframe.cloud
            arrays[f'normals_{i}'] = keyframe.normals
        np.savez_compressed(path, **arrays)

    def load(self, path):
        if self.keyframes or self.last_sequence >= 0:
            raise ValueError('A graph may only be restored into a fresh localizer')
        with np.load(path,allow_pickle=False) as saved:
            for i,pose in enumerate(saved['map_poses']):
                self.graph.add_node(pose)
                desc = saved[f'descriptors_{i}'].copy()
                self.keyframes.append(Keyframe(int(saved['sequences'][i]),float(saved['times'][i]),
                    saved['odom_poses'][i].copy(),pose.copy(),saved[f'points_{i}'].copy(),
                    desc if len(desc) else None,saved[f'cloud_{i}'].copy(),saved[f'normals_{i}'].copy()))
            for ids,z,sigma,loop in zip(saved['edge_ids'],saved['edge_measurements'],saved['edge_sigmas'],saved['edge_loops']):
                self.graph.edges.append((int(ids[0]),int(ids[1]),z.copy(),sigma.copy(),bool(loop)))
        self.localization_required = True
