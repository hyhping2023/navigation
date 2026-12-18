"""Recompute the bounded full-mask tracking rule on original saved evidence."""
from pathlib import Path
import math
import numpy as np
from rgbnav.geometry import base_from_camera,camera_intrinsics
from rgbnav.visual_tracking import projected_tracking_hint
from rgbnav.laser_front import laser_pose_quality
from types import SimpleNamespace


def check_tracking_extent(row,history,folder,config):
    records=[];by_time={r['time_s']:r for r in history if r['time_s']<=row['time_s']}
    checks=[t for t,n in zip(row['controller_state'].get('station_detection_times_s',[]),
        row['controller_state'].get('station_detection_counts',[])) if n]
    cache={}
    def data(r):
        if r['frame'] not in cache:
            with np.load(Path(folder)/f"frame_{r['frame']:06d}.npz") as z:
                names=('map_from_base','lidar_time_s','source_visual_mask','source_visual_camera','source_visual_valid',
                    'source_visual_time_s','source_tracking_support_mask','source_tracking_seed_mask',
                    'source_tracking_seed_camera','source_tracking_seed_time_s')
                cache[r['frame']]={k:z[k].copy() for k in names if k in z}
        return cache[r['frame']]
    try:
        for stamp in checks:
            r=by_time[stamp];visual=r['target_state']
            if visual.get('visual_association')!='causal_visual_prompt_track':continue
            z=data(r);mask=z['source_visual_mask'];support=z['source_tracking_support_mask']
            seed_mask=z['source_tracking_seed_mask'];seed_camera=z['source_tracking_seed_camera']
            seed_time=float(z['source_tracking_seed_time_s']);seed_row=by_time[seed_time]
            if (not bool(z['source_visual_valid']) or float(z['source_visual_time_s'])!=stamp
                    or seed_time!=visual['semantic_tracking_seed_time_s'] or not 0.<=stamp-seed_time<=config['axis_docking']['tracking_seed_memory_s']):return False,records
            if not np.allclose(seed_camera,data(seed_row)['map_from_base']@base_from_camera(config['camera']),rtol=0.,atol=1e-8):return False,records
            accepted_seed=False
            for earlier in history:
                if earlier['time_s']>stamp:break
                state=earlier['target_state']
                if (state.get('visual_last_seen_s')==seed_time and state.get('confirmed')
                        and state.get('visual_association')!='causal_visual_prompt_track'):
                    original=data(earlier)
                    if (bool(original['source_visual_valid']) and float(original['source_visual_time_s'])==seed_time
                            and np.array_equal(original['source_visual_mask'],seed_mask)
                            and np.allclose(original['source_visual_camera'],seed_camera,rtol=0.,atol=1e-8)):
                        accepted_seed=True;break
            if not accepted_seed:return False,records
            previous=max((v for t,v in by_time.items() if t<stamp),key=lambda v:v['time_s'])
            s=previous['controller_state'];base=z['map_from_base'];camera=base@base_from_camera(config['camera'])
            if s.get('metric_facade_installed'):
                front=s.get('metric_front_confirmation')
                if front is None:return False,records
                geometry=SimpleNamespace(tracked=r['tracked'],lidar_time_s=float(z['lidar_time_s']),lidar_diagnostics=r['lidar_pose'])
                front=dict(front,metric_pose_good=laser_pose_quality(geometry,stamp,config['axis_docking']),metric_pose_check_time_s=stamp)
            else:
                front=s.get('laser_front_confirmation');anchor=s.get('support_boundary_front') or previous['target_state'].get('verified_front_anchor')
                if front is None or anchor is None or not anchor.get('geometry_ready'):return False,records
                front=dict(front,geometry_ready=True)
            hint=projected_tracking_hint(seed_mask,seed_camera,seed_time,camera,camera_intrinsics(config['camera']),
                front,stamp,confirmed=visual.get('confirmed'),maximum_age=config['axis_docking']['tracking_seed_memory_s'])
            if hint is None or not np.array_equal(hint['support_mask'],support):return False,records
            intersection=int((mask&support).sum());area=int(mask.sum());seed_area=int(support.sum())
            overlap=intersection/max(area,1);coverage=intersection/max(seed_area,1)
            iou=intersection/max(area+seed_area-intersection,1);ratio=area/max(seed_area,1)
            metrics=visual.get('visual_tracking_metrics') or {}
            numbers=(('tracking_support_overlap',overlap),('tracking_seed_coverage',coverage),
                ('tracking_support_iou',iou),('tracking_area_ratio',ratio))
            if not all(math.isclose(metrics.get(k,-100.),v,rel_tol=0.,abs_tol=1e-9) for k,v in numbers):return False,records
            original_rule=overlap>=.8
            bounded_extent=(metrics.get('tracking_association_rule')=='bounded_full_mask_covers_classified_seed'
                and coverage>=.95 and iou>=.7 and .8<=ratio<=1.4)
            valid=bool(metrics.get('score',0.)>=.7 and (original_rule or bounded_extent))
            records.append(dict(time_s=stamp,source_time_s=seed_time,passed=valid,
                candidate_overlap=overlap,classified_seed_coverage=coverage,iou=iou,area_ratio=ratio))
            if not valid:return False,records
        return True,records
    except (KeyError,ValueError,OSError):return False,records
