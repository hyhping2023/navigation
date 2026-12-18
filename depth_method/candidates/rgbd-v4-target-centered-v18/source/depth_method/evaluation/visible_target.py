"""Post-run RGB review; no image labels or evaluator geometry enter control."""
import math

PROTOCOL='visible_target_center_and_gap_v1'


def assess(review,physical_gap,controller_arrived,contact=False,width=1280):
    left=review.get('left_edge_interval_px',[]);right=review.get('right_edge_interval_px',[])
    valid=(len(left)==len(right)==2 and all(isinstance(x,(int,float)) and math.isfinite(x) for x in [*left,*right])
        and 0<=left[0]<=left[1]<right[0]<=right[1]<width)
    if not valid:return dict(valid_review=False,success=False,reason='missing_or_invalid_visible_extent')
    interval=[(left[0]+right[0])/(2*width),(left[1]+right[1])/(2*width)]
    centered=all(abs(x-.5)<=.05 for x in interval)
    identity=bool(review.get('target_identity_confirmed') and review.get('horizontal_extent_complete'))
    near=bool(math.isfinite(physical_gap) and .15<=physical_gap<=.30)
    return dict(valid_review=True,scoring_protocol=PROTOCOL,visible_center_interval_normalized=interval,
        centered=centered,target_identity_confirmed=identity,physical_body_to_workarea_gap_m=physical_gap,near=near,
        controller_arrived=controller_arrived,success=bool(centered and identity and near and controller_arrived and not contact),
        review_scope='post_run_independent_raw_RGB_review',GT_policy_input=False)
