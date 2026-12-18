"""Current RGB classification plus measured-depth station geometry, without GT."""
from copy import deepcopy
from contextlib import redirect_stdout
import math
from pathlib import Path
import sys
import numpy as np
from .contracts import base_from_optical, pose_matrix, project_depth, transform


class SAM31Camera:
    """Reuse frozen classifier weights; do not construct a radar or monocular model."""
    def __init__(self, config, device='cuda:0'):
        source = Path(__file__).resolve().parents[2] / 'our_method'
        sys.path.insert(0, str(source)); sys.path.insert(0, str(source / 'third_party/sam3'))
        from rgbnav.perception import SAM31
        settings = deepcopy(config)
        settings['front_alignment'] = dict(enabled=False)
        with redirect_stdout(sys.stderr):
            self.model = SAM31(settings, device)
        self.config = config

    def detect(self, frame, category):
        prompt = self.config['categories'][category]['prompt']
        # A support facade below a tabletop need not overlap the object mask.
        # Fetch it explicitly; geometric association is checked by TargetTracker.
        model = self.model
        from PIL import Image
        with model.torch.inference_mode(), model.torch.autocast('cuda', dtype=model.torch.bfloat16):
            state = model.processor.set_image(Image.fromarray(frame.rgb))
            output = model._decode(model.processor.set_text_prompt(state=state, prompt=prompt), frame.rgb.shape[:2])
            surfaces = model._decode(model.processor.set_text_prompt(state=state,
                prompt=self.config['categories'][category]['surface_prompt']), frame.rgb.shape[:2])
        return [dict(mask=d['mask'], score=d['score'], surfaces=surfaces) for d in output]


def vertical_plane(points, settings):
    points = np.asarray(points)
    if len(points) < settings['min_surface_points']: return None
    rng = np.random.default_rng(17); best = None
    for _ in range(100):
        triple = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(triple[1]-triple[0], triple[2]-triple[0]); length = np.linalg.norm(normal)
        if length < 1e-6: continue
        normal /= length
        if abs(normal[2]) > .2: continue
        inliers = np.abs((points-triple[0]) @ normal) < settings['plane_tolerance_m']
        if best is None or inliers.sum() > best.sum(): best = inliers
    if best is None or best.mean() < settings['min_plane_inlier_ratio'] or best.sum() < settings['min_surface_points']:
        return None
    selected = points[best]; center = np.median(selected, axis=0)
    _, singular, vt = np.linalg.svd(selected-center, full_matrices=False)
    if singular[1] < .03 or abs(vt[-1, 2]) > .2: return None
    normal = vt[-1, :2]; normal /= np.linalg.norm(normal)
    return center, normal, float(best.mean())


class TargetTracker:
    def __init__(self, config, category):
        if category not in config['categories']: raise ValueError('Unknown classroom station')
        self.config = config; self.category = category; self.fix = None
        self.observations = []; self.last_sequence = -1; self.mask_center = None

    def update(self, frame, pose, detections):
        if frame.sequence <= self.last_sequence: raise ValueError('Target evidence must come from a new frame')
        self.last_sequence = frame.sequence
        map_from_camera = pose_matrix(pose) @ base_from_optical(self.config['camera'])
        candidates = []
        for detection in detections:
            mask = np.asarray(detection['mask'], bool)
            if mask.shape != frame.depth_m.shape or mask.sum() < self.config['perception']['min_mask_pixels'] or detection['score'] < self.config['perception']['threshold']: continue
            points = transform(project_depth(frame.depth_m, self.config['camera'], stride=2, mask=mask), map_from_camera)
            if len(points) < 20: continue
            center = np.median(points, axis=0)
            for surface in detection.get('surfaces', []):
                support = np.asarray(surface['mask'], bool)
                if support.shape != mask.shape or surface['score'] < self.config['perception']['threshold']: continue
                cloud = transform(project_depth(frame.depth_m, self.config['camera'], stride=2, mask=support), map_from_camera)
                plane = vertical_plane(cloud, self.config['docking'])
                if plane is None: continue
                surface_center, normal, quality = plane
                if np.linalg.norm(surface_center[:2] - center[:2]) > self.config['docking']['max_target_surface_xy_m']: continue
                if np.dot(normal, pose[:2]-surface_center[:2]) < 0: normal = -normal
                # A tabletop's center is not automatically its navigable front edge.
                # Board/sink require a classified, associated vertical support surface.
                candidates.append(dict(center=center, surface=surface_center, normal=normal,
                    quality=quality, score=float(detection['score']),
                    mask_center=float(np.nonzero(mask)[1].mean() / mask.shape[1])))
        if not candidates: return
        selected = max(candidates, key=lambda x: x['score'] * x['quality'])
        if self.fix is not None and (np.linalg.norm(selected['center'][:2]-self.fix['center'][:2]) > .3 or np.dot(selected['normal'], self.fix['normal']) < math.cos(math.radians(25))):
            self.observations = []
        self.observations.append((frame.sequence, frame.time_s)); self.observations = self.observations[-10:]
        self.fix = dict(selected, time_s=frame.time_s, sequence=frame.sequence)
        self.mask_center = selected['mask_center']

    def confirmed(self, time_s):
        p = self.config['perception']
        return bool(self.fix is not None and len(self.observations) >= p['confirmation_observations'] and
            self.observations[-1][1] - self.observations[0][1] >= p['confirmation_span_s'] - 1e-8 and
            0 <= time_s-self.fix['time_s'] <= p['max_age_s'])

    def goal(self):
        if self.fix is None: return None
        distance = self.config['robot']['footprint_xy_m'][2] + self.config['docking']['surface_standoff_m']
        xy = self.fix['surface'][:2] + self.fix['normal'] * distance
        return np.array([*xy, math.atan2(-self.fix['normal'][1], -self.fix['normal'][0])])
