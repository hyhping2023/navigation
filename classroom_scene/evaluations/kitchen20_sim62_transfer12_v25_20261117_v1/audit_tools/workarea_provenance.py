"""Recompute v25 mask completeness from saved masks, depth and estimated SLAM.

This audit consumes no physical truth. A clipped measurement needs a genuinely
raw-complete, committed ancestor; cropped observations never become ancestors.
"""
import json
import sys
from functools import lru_cache
import numpy as np
from PIL import Image


class WorkareaAudit:
    def __init__(self, rows, case):
        self.rows = {r['observation_sequence']: r for r in rows}
        self.case = case
        sys.path[:0] = [str(case/'source_snapshot/depth_method'), str(case/'source_snapshot/our_method')]
        from femto_dev.navigation import NativeAdapter
        self.config = json.loads((case/'derived_config.json').read_text())
        self.adapter = NativeAdapter(self.config)
        self.views = {}
        self.commit_sequences = set()
        for r in rows:
            track = r['v4']['target_track']
            v = track.get('latest_view')
            if v is not None:
                self.views.setdefault(v['sequence'], v)
            assoc = track.get('association', {})
            if assoc.get('reason') == 'stopped_complete_pair_committed':
                self.commit_sequences.add(assoc['confirmation_sequences'][-1])
        self.details = {}
        from faucet_provenance import FaucetProof
        self.faucet=FaucetProof(self)

    @lru_cache(None)
    def frame(self, seq):
        from femto_dev.navigation import NativeFrame
        t = self.rows[seq]['observation_time_s']
        return NativeFrame(np.asarray(Image.open(self.case/'rgb'/f'{seq:06d}.png').convert('RGB')),
            np.load(self.case/'depth_f32'/f'{seq:06d}.npy'), t, t, t, seq)

    @lru_cache(None)
    def masks(self, seq):
        path = self.case/'inference'/f'{seq:06d}.response.npz'
        if not path.exists(): return []
        with np.load(path) as data:
            return [(m.copy(), float(s)) for m, s in zip(data['masks'], data['scores'])]

    def graph(self, seq):
        from femto_dev.stage2_slam import compose, inverse, relative
        d = self.rows[seq]['slam']
        class LoggedGraph:
            anchor_id = max(0, len(d['keyframe_map_poses'])-1)
            def source_pose(self, anchor, pose):
                return compose(inverse(np.asarray(d['map_from_odom'])), compose(
                    np.asarray(d['keyframe_map_poses'][anchor]), relative(
                        np.asarray(d['keyframe_odom_poses'][anchor]), pose)))
        return LoggedGraph()

    def raw_complete(self, mask):
        y, x = np.nonzero(mask)
        h, w = mask.shape
        b = self.config['development']['stage2_navigation']['operable']['staging_view_border_fraction']
        return bool(len(x) and x.min()>b*w and x.max()<w-1-b*w and y.min()>b*h and y.max()<h-1-b*h)

    @lru_cache(None)
    def ancestor(self, seq):
        from rgbd_v4.associated_surface import SurfaceMeasurement
        from rgbd_v4.task_region import workarea_mask
        from rgbd_v4.target import mask_bounds
        from rgbd_v4.staging_plan import capture_extent
        row = self.rows[seq]
        view = self.views.get(seq, {})
        for mask, score in self.masks(seq):
            if not self.raw_complete(mask): continue
            if view.get('raw_bounds') is not None and mask_bounds(mask)['bounds'] != view['raw_bounds']: continue
            t = SurfaceMeasurement(self.config, row['goal_category'], self.adapter, self.graph(seq))
            if t.update_native(self.frame(seq), np.asarray(row['estimated_pose_se2']),
                [dict(mask=workarea_mask(mask, row['goal_category']), score=score)]):
                capture_extent(t, self.frame(seq), np.asarray(row['estimated_pose_se2']))
                return t.view_extent
        return None

    def complete(self, seq):
        if seq in self.details: return self.details[seq]['complete']
        from rgbd_v4.workarea_view import WorkareaViewTrack
        from rgbd_v4.target import mask_bounds
        row = self.rows[seq]
        view = self.views.get(seq, {})
        if view.get('completeness_basis')=='associated_faucet_anchor':
            valid=self.faucet.faucet(seq)
            self.details[seq]=dict(sequence=seq,complete=valid,scope='associated faucet anchor, not complete body extent',proof=self.faucet.details.get(seq),actual_view=view)
            return valid
        coverage = view.get('extent_coverage', {})
        ancestor_seq = coverage.get('source_sequence')
        if ancestor_seq is None:
            prior = [s for s in self.commit_sequences if s<seq and self.rows[s]['leg']==row['leg']
                and any(self.raw_complete(m) for m, _ in self.masks(s))]
            ancestor_seq = max(prior) if prior else None
        t = WorkareaViewTrack(self.config, row['goal_category'], self.adapter, self.graph(seq))
        valid_ancestor = bool(ancestor_seq is not None and ancestor_seq<seq and
            ancestor_seq in self.commit_sequences and self.rows[ancestor_seq]['leg']==row['leg'])
        if valid_ancestor: t.full_instance_extent = self.ancestor(ancestor_seq)
        options = []
        for mask, score in self.masks(seq):
            if score<self.config['perception']['threshold'] or mask.sum()<self.config['perception']['min_mask_pixels']: continue
            if view.get('sequence')==seq and view.get('raw_bounds') is not None and mask_bounds(mask)['bounds']!=view['raw_bounds']: continue
            bounds, _ = t._prepare_observation(mask, self.frame(seq), np.asarray(row['estimated_pose_se2']))
            proof = bounds['extent_coverage']
            options.append(dict(raw_bounds=bounds['raw_bounds'], workarea_bounds=bounds['bounds'],
                raw_complete=bounds['raw_complete_view'], workarea_complete=bounds['workarea_complete'],
                complete=bounds['complete_view'], completeness_basis=bounds['completeness_basis'],
                recomputed_coverage=proof, raw_complete_ancestor=valid_ancestor,
                ancestor_sequence=ancestor_seq))
        accepted = any(o['complete'] for o in options)
        self.details[seq] = dict(sequence=seq, complete=accepted, candidates=options,
            actual_view=view, estimated_state_only=True)
        return accepted

    def surface_valid(self,seq):
        if self.rows[seq]['goal_category']=='sink' and self.rows[seq]['leg'] in self.faucet.calibrations:
            return self.faucet.surface(seq)
        return self.complete(seq)
