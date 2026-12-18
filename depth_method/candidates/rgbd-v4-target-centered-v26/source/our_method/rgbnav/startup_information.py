"""Rank stopped startup observations against actual unproven body polygons.

Visibility is a prediction used only for ranking. All executed motions still
pass the original current-map sweep, lease and every early braking check.
"""
import math
import time

import numpy as np

from .curvature_map import advance
from .motion_lease import leased_motion_safe
from .ray_refinement import clip_polygon, independent


def area(polygon):
    if len(polygon) < 3: return 0.
    return abs(float(np.cross(polygon, np.roll(polygon, -1, axis=0)).sum())) * .5


def body_gaps(checker, pose, distance):
    """Return the exact unknown-cell body pieces not proven by the ego or rays."""
    g = checker.grid; context = getattr(g, 'ray_refinement', None)
    view = getattr(context, 'current', None)
    prior = context.prior() if view is not None else None
    a, b, c, d = g.config['robot']['footprint_xy_m']
    q = advance(pose, [distance, 0.], 1.)
    cs, sn = math.cos(q[2]), math.sin(q[2])
    rotation = np.array([[cs, -sn], [sn, cs]])
    body = np.array([[a, b], [c, b], [c, d], [a, d]]) @ rotation.T + q[:2]
    cells = checker.cells_under_body(q[:2], q[2], 0.)
    result = []
    if cells is None: return result
    for cell in cells[~checker.known[tuple(cells.T)]]:
        xy = g.xy(cell); lo = xy - g.resolution / 2; hi = xy + g.resolution / 2
        polygon = body
        for normal, offset in (([1., 0.], lo[0]), ([-1., 0.], -hi[0]),
                               ([0., 1.], lo[1]), ([0., -1.], -hi[1])):
            polygon = clip_polygon(polygon, np.asarray(normal), offset)
        pieces = []
        if view is None: pieces.append(polygon)
        else:
            remaining = polygon
            for normal, offset in (([1., 0.], a), ([-1., 0.], -c),
                                   ([0., 1.], b), ([0., -1.], -d)):
                normal = view.rotation @ normal
                offset += float(normal @ view.pose[:2])
                outside = clip_polygon(remaining, -normal, -offset)
                if (len(outside) and np.max(offset - outside @ normal) > 1e-10
                        and (prior is None or not view.polygon_free(outside)
                             or not prior.polygon_free(outside))): pieces.append(outside)
                remaining = clip_polygon(remaining, normal, offset)
        for piece in pieces:
            size = area(piece)
            if size > 1e-10: result.append((tuple(cell), piece, size))
    return result


class StartupInformation:
    def __init__(self, observer, checker, pose, previous, remaining_distance):
        self.o = observer; self.c = checker; self.g = checker.grid
        self.pose = np.asarray(pose); self.previous = previous; self.remaining = remaining_distance
        # Nearest blocked retreat is the immediate observability problem.
        self.polygons = []; self.weights = []; self.sources = []
        for distance in (-.01, -.02, -.05):
            gaps = body_gaps(checker, pose, distance)
            if gaps:
                self.polygons = [p for _, p, _ in gaps]
                self.weights = np.array([size for _, _, size in gaps])
                self.sources = [dict(cell=[int(v) for v in cell], area_m2=size, polygon=p.tolist()) for cell, p, size in gaps]
                self.probe_distance = distance
                break
        self.history = getattr(getattr(self.g, 'ray_refinement', None), 'history', [])
        self.witnesses = [[v.pose for v in self.history if v.polygon_free(p)] for p in self.polygons]
        for source,witnesses in zip(self.sources,self.witnesses):source['historical_free_witnesses']=len(witnesses)
        self.baseline_clearance = observer.obstacle_distance(checker, pose[:2])

    def visible(self, pose):
        if not self.polygons: return 0.
        points = np.concatenate([np.vstack((p, p.mean(0))) for p in self.polygons])
        cs, sn = math.cos(pose[2]), math.sin(pose[2])
        offset = np.asarray(self.o.config['lidar']['base_from_lidar_translation_m'])[:2]
        origin = pose[:2] + np.array([[cs, -sn], [sn, cs]]) @ offset
        delta = points - origin; distance = np.linalg.norm(delta, axis=1)
        bearing = (np.arctan2(delta[:, 1], delta[:, 0]) - pose[2]) % (2 * math.pi)
        beams = np.rint(bearing / (2 * math.pi) * len(self.o.self_ranges)).astype(int) % len(self.o.self_ranges)
        visible = self.o.self_ranges[beams] > distance + .015
        rays = origin + np.linspace(0., 1., 14)[None, :, None] * delta[:, None, :]
        cells = self.g.cells(rays); inside = self.g.inside(cells)
        clipped = np.clip(cells, 0, np.asarray(self.g.seen.shape) - 1)
        visible &= ~(self.c.occupied[tuple(np.moveaxis(clipped, -1, 0))] | ~inside).any(1)
        offset = 0; score = 0.
        for polygon, weight, witnesses in zip(self.polygons, self.weights, self.witnesses):
            count = len(polygon) + 1
            # An old real witness can pair with a new independent observation.
            support = 1. if any(independent(pose, old) for old in witnesses) else .5
            score += weight * float(visible[offset:offset + count].mean()) * support
            offset += count
        return score / max(float(self.weights.sum()), 1e-12)

    def select(self):
        began = time.monotonic(); o = self.o; c = self.c; p = self.pose
        if not self.polygons: return None
        can_turn = o.turn_actions < o.settings['maximum_peek_actions']
        turns = []
        if can_turn:
            angles = np.arange(-.36, .361, .03)
            poses = np.tile(p, (len(angles), 1)); poses[:, 2] += angles
            valid = c.batch_poses(poses, kind='turn'); middle = len(angles) // 2
            lower = upper = middle
            if valid[middle]:
                while lower > 0 and valid[lower - 1]: lower -= 1
                while upper + 1 < len(angles) and valid[upper + 1]: upper += 1
                for sign, extent in ((-1., -angles[lower]), (1., angles[upper])):
                    extent=max(0.,extent-o.settings['rotation_reserve_rad'])
                    for size in (.09, .18, .27, .36, extent):
                        angle = sign * min(size, extent)
                        if abs(angle) >= .045 and not any(abs(angle - old) < 1e-8 for old in turns):
                            turns.append(float(angle))
        proposals = []
        baseline_visibility = self.visible(p)
        for angle in turns:
            end = advance(p, [0., angle], 1.)
            proposals.append(dict(kind='turn', sign=float(np.sign(angle)), length=abs(angle),
                angle=angle, distance=0., end=end, future=end, seconds=abs(angle)/.30+.6))
        if o.translation_actions < o.settings['maximum_translation_actions']:
            for distance in (*o.settings['forward_distances_m'], *[-d for d in o.settings['reverse_distances_m']]):
                if (abs(distance) + .005 > self.remaining or distance < 0. and
                        (o.reverse_distance + abs(distance) > o.settings['maximum_reverse_m']
                         or o.new_reverse_maneuver(distance) and o.reverse_actions >= o.settings['maximum_reverse_actions'])):
                    continue
                end = advance(p, [distance, 0.], 1.)
                proposals.append(dict(kind='translation', sign=float(np.sign(distance)), length=abs(distance),
                    angle=0., distance=distance, end=end, future=end,
                    seconds=abs(distance)/(.08 if distance>0 else .06)+.6))
        endpoints = np.array([q['end'] for q in proposals])
        if not len(endpoints): return self.finish([], began)
        headings = np.linspace(-math.pi, math.pi, 12, endpoint=False)
        samples = np.repeat(endpoints, len(headings), axis=0)
        # A full-rotation site's geometry depends on XY, not its starting yaw.
        # Keeping a fixed heading grid prevents sampling alias from appearing
        # to improve rotation coverage merely by turning at the same point.
        samples[:, 2] = np.tile(headings,len(endpoints))
        coverage = c.batch_poses(samples, kind='turn').reshape(-1, len(headings)).mean(1)
        base_poses = np.tile(p, (len(headings), 1)); base_poses[:, 2] = headings
        base_coverage = float(c.batch_poses(base_poses, kind='turn').mean())
        for item, fraction in zip(proposals, coverage):
            observed=(advance(p,[0.,item['angle']-item['sign']*.015],1.)
                      if item['kind']=='turn' else item['end'])
            gain = self.visible(observed)
            clearance = o.obstacle_distance(c, item['end'][:2])
            repeated = any(np.linalg.norm(item['end'][:2] - old[:2]) < .015
                           and abs(math.atan2(math.sin(item['end'][2]-old[2]),math.cos(item['end'][2]-old[2]))) < .08
                           for old in o.observed_views)
            item.update(gap_visible_fraction=gain, gap_gain=gain-baseline_visibility,
                rotation_fraction=float(fraction), geometric_obstacle_distance_m=clearance,
                repeated_view=bool(repeated))
            # Repeated views are a soft cost: the missing polygon and real
            # independent witnesses decide if returning there can be useful.
            item['score'] = (6.*gain + 2.*(fraction-base_coverage)
                + 12.*(clearance-self.baseline_clearance) - .18*item['seconds'] - .25*repeated)
        # Only the best few current-map-feasible short moves receive two-step
        # lookahead. A future view contributes only after its entire turn is
        # already checked; it never certifies unknown space.
        moves = sorted([q for q in proposals if q['kind']=='translation' and q['length']<=.05],
                       key=lambda q:q['score'], reverse=True)[:3]
        if can_turn:
            for item in moves:
                for angle in (-.18, .18):
                    if o.turn_travel+abs(angle)>o.settings['maximum_peek_travel_rad']:continue
                    future = advance(item['end'], [0., angle-float(np.sign(angle))*.015], 1.)
                    future_gain = self.visible(future)
                    if future_gain <= item['gap_visible_fraction'] + .08: continue
                    reserved=angle+float(np.sign(angle))*o.settings['rotation_reserve_rad']
                    if not c.motion(item['end'], [0., reserved], 1.): continue
                    if not leased_motion_safe(c,item['end'],[0.,0.],[0.,float(np.sign(angle))*.06]):continue
                    clone = dict(item); clone['future'] = future
                    clone['lookahead_turn_rad'] = angle
                    clone['score'] += 3.*(future_gain-item['gap_visible_fraction']) - .18*(abs(angle)/.30+.6)
                    clone['lookahead_gap_visible_fraction'] = future_gain
                    proposals.append(clone)
        evaluated = []
        for item in sorted(proposals, key=lambda q:q['score'], reverse=True):
            entry = {k:v for k,v in item.items() if k not in ['end','future']}
            entry['kind'] = 'peek' if item['kind']=='turn' else 'translation'
            entry['distance_m'] = item['distance']; entry['angle_rad'] = item['angle']
            evaluated.append(entry)
            # Stop spending actions on known, non-improving views. A move can
            # still improve physical clearance even before a new view is open.
            useful = (item['gap_gain'] > .025 or item.get('lookahead_gap_visible_fraction',0.) > baseline_visibility+.08
                      or item['kind']=='translation' and
                      item['geometric_obstacle_distance_m'] > self.baseline_clearance+.015)
            if (not useful and item['kind']=='translation'
                    and item['rotation_fraction'] > base_coverage+.07):
                # More disconnected free headings are not enough: the new
                # position must actually enlarge the connected turning range.
                base_span=o.site_value(c,p)[1]['connected_turn_span_rad']
                end_span=o.site_value(c,item['end'])[1]['connected_turn_span_rad']
                entry.update(connected_turn_span_before_rad=base_span,connected_turn_span_after_rad=end_span)
                useful=end_span>base_span+.06
            if not useful:
                entry.update(safe=False,rejection='no_targeted_observation_or_clearance_progress'); continue
            if item['kind']=='turn':
                if o.turn_travel+item['length'] > o.settings['maximum_peek_travel_rad']:
                    entry.update(safe=False,rejection='peek_budget');continue
                motion=[0.,item['angle']]
            else: motion=[item['distance'],0.]
            if not c.motion(p,motion,1.):
                entry.update(safe=False,rejection='current_map_body_or_obstacle_sweep');continue
            o.kind=item['kind'];o.sign=item['sign'];o.length=item['length'];o.start=p.copy()
            if o.choose_command(c,p,self.previous,self.remaining) is None:
                entry.update(safe=False,rejection='native_lease_or_complete_braking');continue
            exploration=(item['kind']=='translation' and item['rotation_fraction']<=base_coverage+.07)
            if exploration and o.exploration_actions>=2:
                entry.update(safe=False,rejection='bounded_exploration_budget');continue
            entry['safe']=True
            entry['exploration']=bool(exploration)
            o.path=np.array([p,item['end']]);o.action_id+=1
            o.pending_connection=False;o.force_translation=False
            if item['kind']=='turn':
                o.turn_actions+=1;o.station_peeks.add(('targeted',o.action_id))
            else:
                o.translation_actions+=1;o.reverse_actions+=int(o.new_reverse_maneuver(item['distance']))
                o.exploration_actions+=int(exploration)
            self.finish(evaluated,began,entry)
            return True
        return self.finish(evaluated,began)

    def finish(self,evaluated,began,chosen=None):
        self.o.decision=dict(time_s=float(self.g.time),policy='targeted_body_gap_joint_observation_and_motion',
            blocker_probe_distance_m=self.probe_distance,unproven_body_area_m2=float(self.weights.sum()),
            blocker_polygons=self.sources,candidates=evaluated,chosen=chosen,
            selection_wall_s=time.monotonic()-began,predicted_visibility_is_not_free_space=True)
        return chosen is not None
