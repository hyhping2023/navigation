"""Image-derived rim candidates for discrete VLM semantic selection."""
import numpy as np
from .target_surface import measure_front_edge


def front_rim_candidates(data,ed,er,bounds,*,frame_id,observed_s):
    image=data["rgb"].astype(float);h,w=image.shape[:2]
    # Long image-row changes propose visible edges; depth checks reject floor,
    # horizontal planes and a background below a nearer foreground surface.
    profile=np.median(image[:,int(.15*w):int(.85*w)],axis=1)
    score=np.linalg.norm(np.diff(profile,axis=0),axis=1)
    order=np.argsort(-score,kind="stable");rows=[]
    for row in order:
        if row<.1*h or row>.9*h or any(abs(row-old)<12 for old in rows):continue
        rows.append(int(row))
        if len(rows)>=8:break
    result=[]
    for row in sorted(rows):
        roi=[.1,max(0,row-6)/h,.9,min(h,row+7)/h]
        measurement=measure_front_edge(data["depth_optical_z_m"],data["depth_K"],data["rgb_K"],ed,er,image.shape,roi,bounds,
            frame_id=frame_id,observed_s=observed_s)
        result.append({"candidate_id":chr(65+len(result)),"row":row,"rgb_roi_normalized":roi,
            "image_row_score":float(score[row]),"measurement":measurement})
    return result
