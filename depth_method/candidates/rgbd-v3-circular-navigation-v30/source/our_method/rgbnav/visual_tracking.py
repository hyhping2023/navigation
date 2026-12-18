"""Causal visual prompts projected from a previously classified target mask."""
import cv2
import numpy as np


def projected_tracking_hint(mask, source_camera, source_time, current_camera, intrinsics,
                            front, time_s, *, confirmed, maximum_age=60.):
    if (not confirmed or mask is None or source_camera is None or front is None
            or not front.get('geometry_ready',False)
            or not 0. <= time_s-source_time <= maximum_age):
        return None
    if front.get('source')=='metric_RGB_multiview_facade':
        if (front.get('metric_geometry_sources',0)<3
                or not front.get('metric_pose_good')
                or not 0.<=time_s-front.get('metric_pose_check_time_s',-1e6)<=.15
                or not 0.<=time_s-front.get('metric_measurement_time_s',-1e6)<=maximum_age):return None
    elif not 0.<=time_s-front.get('range_sensor_time_s',-1e6)<=.25:return None
    height,width=mask.shape
    rows,columns=np.nonzero(mask)
    if len(rows)<80:return None
    indices=np.linspace(0,len(rows)-1,min(1500,len(rows))).astype(int)
    rows,columns=rows[indices],columns[indices]
    rays=np.column_stack(((columns-intrinsics[0,2])/intrinsics[0,0],
        (rows-intrinsics[1,2])/intrinsics[1,1],np.ones(len(rows))))
    direction=rays@source_camera[:3,:3].T
    normal=np.asarray(front['normal_xy']);center=np.asarray(front['center_xy'])
    denominator=direction[:,:2]@normal
    numerator=float(normal@(center-source_camera[:2,3]))
    distance=np.divide(numerator,denominator,out=np.full(len(rows),np.nan),where=abs(denominator)>.05)
    world=source_camera[:3,3]+direction*distance[:,None]
    optical=(world-current_camera[:3,3])@current_camera[:3,:3]
    valid=np.isfinite(optical).all(1)&(distance>.1)&(distance<8.)&(optical[:,2]>.1)
    if valid.sum()<20:return None
    projected=optical[valid,:2]/optical[valid,2,None]
    projected=projected*np.array([intrinsics[0,0],intrinsics[1,1]])+intrinsics[:2,2]
    original=np.column_stack((columns[valid],rows[valid])).astype(np.float64)
    homography,_=cv2.findHomography(original,projected,0)
    if homography is None or not np.isfinite(homography).all():return None
    support=cv2.warpPerspective(mask.astype(np.uint8),homography,(width,height),flags=cv2.INTER_NEAREST).astype(bool)
    v,u=np.nonzero(support)
    if len(v)<80:return None
    x0,x1=max(0.,float(u.min())-.025*width),min(float(width),float(u.max()+1)+.025*width)
    y0,y1=max(0.,float(v.min())-.025*height),min(float(height),float(v.max()+1)+.025*height)
    if x1-x0<10 or y1-y0<10:return None
    return dict(box=[(x0+x1)/(2*width),(y0+y1)/(2*height),min(.98,(x1-x0)/width),min(.98,(y1-y0)/height)],
        support_mask=support,semantic_source_time_s=float(source_time),confirmed_seed=True,
        current_frame_only=True,maximum_seed_age_s=maximum_age)


def valid_visual_track(detection,*,allow_extent_growth=False):
    if detection.get('tracking_support_overlap',0.)>=.8:return True
    return bool(allow_extent_growth
        and detection.get('score',0.)>=.7
        and detection.get('tracking_association_rule')=='bounded_full_mask_covers_classified_seed'
        and detection.get('tracking_seed_coverage',0.)>=.95
        and detection.get('tracking_support_iou',0.)>=.70
        and .8<=detection.get('tracking_area_ratio',0.)<=1.4)


def associated_visual_tracks(candidates,hint,category,*,minimum_score=.7,minimum_pixels=80,allow_extent_growth=False):
    if hint is None or not hint.get('confirmed_seed'):return []
    support=hint['support_mask'];tracks=[]
    for candidate in candidates:
        mask=np.asarray(candidate['mask'],bool)
        if mask.shape!=support.shape or mask.sum()<minimum_pixels or candidate['score']<minimum_score:continue
        intersection=int((mask&support).sum());area=int(mask.sum());seed_area=int(support.sum())
        overlap=float(intersection/max(1,area));coverage=float(intersection/max(1,seed_area))
        iou=float(intersection/max(1,area+seed_area-intersection));ratio=float(area/max(1,seed_area))
        rule='candidate_inside_projected_seed' if overlap>=.8 else 'bounded_full_mask_covers_classified_seed'
        metrics=dict(tracking_support_overlap=overlap,tracking_seed_coverage=coverage,
            tracking_support_iou=iou,tracking_area_ratio=ratio,tracking_association_rule=rule)
        if not valid_visual_track(dict(metrics,score=candidate['score']),allow_extent_growth=allow_extent_growth):continue
        track=dict(candidate,category=category,tracking_only=True,
            detection_source='causal_projected_visual_prompt',tracking_support_overlap=overlap,
            semantic_source_time_s=hint['semantic_source_time_s'],
            maximum_seed_age_s=hint['maximum_seed_age_s'],**{k:v for k,v in metrics.items() if k!='tracking_support_overlap'})
        if allow_extent_growth:track['tracking_support_mask']=support.copy()
        tracks.append(track)
    return tracks
