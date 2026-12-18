"""Measured object extents for identity, independent of the support facade.

Coordinates are relative to the anchored target centre/normal, so SE2 graph
corrections cannot detach this reference from its original measurement.
Identity-only updates never renew the reference or any geometry timestamp.
"""
import numpy as np


def coordinates(points, fix):
    normal = np.asarray(fix['normal'])
    tangent = np.array([-normal[1], normal[0]])
    delta = np.asarray(points)[:, :2] - np.asarray(fix['center'])[:2]
    return np.column_stack((delta @ tangent, delta @ normal, np.asarray(points)[:, 2]))


def capture(points, fix, frame, settings):
    points = np.asarray(points)
    if len(points) < 20 or not np.isfinite(points).all():
        return None
    low, high = np.quantile(coordinates(points, fix), settings['quantiles'], axis=0)
    return dict(bounds_local_tangent_normal_z_m=[low.tolist(), high.tolist()],
                source_sequence=int(frame.sequence), source_time_s=float(frame.time_s),
                measured_points=len(points), free_space_authority=False)


def match(points, fix, frame, settings):
    reference = fix.get('object_depth_reference')
    if reference is None or not 0 <= frame.time_s-reference['source_time_s'] <= settings['maximum_source_age_s']:
        return None
    points = np.asarray(points)
    if len(points) < 20 or not np.isfinite(points).all():
        return None
    local = coordinates(points, fix)
    low, high = np.asarray(reference['bounds_local_tangent_normal_z_m'])
    margin = np.array([settings['horizontal_tolerance_m']]*2+[settings['height_tolerance_m']])
    good = ((local >= low-margin) & (local <= high+margin)).all(axis=1)
    center = np.median(local, axis=0)
    if good.sum() < 20 or good.mean() < .5 or not ((center >= low-margin) & (center <= high+margin)).all():
        return None
    return good
