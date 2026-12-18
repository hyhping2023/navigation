"""Observed ground coverage for a slice query, without moving its Z baseline.

Wheel contact geometry and calibrated vertical errors are not available. This
report deliberately cannot certify wheel support or grant motion authority.
"""
import numpy as np


def observed_support(index,body,pose,occupied=None,height_band=(-.01,.01)):
    box=body.boxes[0]
    cells=body.footprint_cells(box,pose,index.origin[:2],index.resolution[0])
    inside=((cells>=0)&(cells<np.asarray(index.shape[:2]))).all(1)
    floor=index.project(*height_band,occupied)
    observed=np.zeros(len(cells),bool);observed[inside]=floor['measured'][tuple(cells[inside].T)]
    return dict(classification='observed_reference_floor_coverage_only',reference_z_m=0.,
        height_band_m=list(height_band),footprint_columns=len(cells),
        columns_with_measured_ground=int(observed.sum()),missing_ground_columns=int((~observed).sum()),
        unknown_ground_is_free=False,per_column_height_normalization=False,
        floor_points_removed_from_3d_map=False,wheel_support_certified=False,
        wheel_contact_geometry_available=False,creates_motion_authority=False)
