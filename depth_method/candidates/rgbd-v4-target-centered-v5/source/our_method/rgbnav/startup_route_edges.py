"""Exact, map-local batching of the original startup edge samples."""
import math

import numpy as np

from .curvature_map import advance


class StartupRouteEdges:
    def __init__(self, checker):
        self.checker = checker
        self.cache = {}
        self.batch_calls = self.tested_poses = self.cache_hits = 0

    def poses(self, poses, kind='move'):
        poses = np.asarray(poses, float).reshape(-1, 3)
        keys = [(kind, *q) for q in poses]
        missing = {}
        for key, q in zip(keys, poses):
            if key not in self.cache: missing[key] = q
            else: self.cache_hits += 1
        items = list(missing.items())
        for start in range(0, len(items), 128):
            chunk = items[start:start + 128]
            valid = self.checker.batch_poses([q for _, q in chunk], kind=kind)
            self.batch_calls += 1; self.tested_poses += len(chunk)
            self.cache.update((key, bool(ok)) for (key, _), ok in zip(chunk, valid))
        return np.asarray([self.cache[key] for key in keys], bool)

    def motions(self, pose, primitives):
        """Match endpoint check plus ArcChecker.motion, with no pose rounding."""
        if not primitives: return np.empty(0, bool)
        endpoints = [advance(pose, edge, 1.) for edge in primitives]
        valid = self.poses(endpoints)
        groups = {'move': [], 'turn': []}
        spans = {}
        for index in np.flatnonzero(valid):
            v, w = primitives[index]
            count = max(2, int(math.ceil(abs(v) / (self.checker.grid.resolution * .4))) + 1,
                        int(math.ceil(abs(w) / .03)) + 1)
            kind = 'turn' if abs(v) < 1e-8 else 'move'
            start = len(groups[kind])
            groups[kind].extend(advance(pose, (v, w), t) for t in np.linspace(0., 1., count))
            spans[index] = kind, start, start + count
        answers = {kind: self.poses(q, kind) for kind, q in groups.items() if q}
        for index, (kind, start, end) in spans.items():
            valid[index] = answers[kind][start:end].all()
        return valid

    def diagnostics(self):
        return dict(exact_edge_batch_calls=self.batch_calls, exact_edge_poses_tested=self.tested_poses,
                    exact_edge_cache_hits=self.cache_hits, cached_answers_are_current_map_only=True)
