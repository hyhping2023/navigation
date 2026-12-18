"""Private validation of Femto calibration using a rendered ring and a physical plate."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def check(folder):
    m=json.loads((folder/"private/manifest.json").read_text())
    if m["task_id"]!="U2": raise ValueError("expected U2 plate and serving ring")
    report=json.loads((folder/"receipt.json").read_text())
    cam=report["camera"]
    rgb=np.asarray(Image.open(folder/"rgb.png")).astype(float)
    depth=np.asarray(Image.open(folder/"depth_registered.png")).astype(float)/1000
    height,width=depth.shape
    fx,fy,cx,cy=cam["K_fx_fy_cx_cy"]["RGB"]
    base_to_layout=np.eye(4)
    base_to_layout[:3,:3]=Rotation.from_euler("z",m["dock"]["yaw_deg"],degrees=True).as_matrix()
    base_to_layout[:3,3]=m["dock"]["position_m"]
    optical_to_layout=base_to_layout @ np.asarray(cam["rgb_optical_to_base"])
    def project(points):
        optical=(np.c_[points,np.ones(len(points))] @ np.linalg.inv(optical_to_layout).T)[:,:3]
        pixels=optical[:,:2]/optical[:,2,None]*[fx,fy]+[cx,cy]
        return pixels,optical[:,2]
    marker=m["regions"]["serving_ring"]
    theta=np.arange(256)*np.pi/128
    ring=np.array(marker["center_m"])+np.c_[np.cos(theta)*marker["size_m"][0]/2,
                         np.sin(theta)*marker["size_m"][1]/2, np.full(len(theta),.001)]
    uv,z=project(ring)
    inside=(uv[:,0]>=0)&(uv[:,0]<width)&(uv[:,1]>=0)&(uv[:,1]<height)&(z>0)
    r,g,b=rgb.transpose(2,0,1)
    v,u=np.nonzero((b>45)&(b>1.45*g)&(g>1.4*r))
    if not len(v) or not inside.any(): raise ValueError("no comparable visible ring")
    distances=cKDTree(np.c_[u,v]).query(uv[inside])[0]
    actual=report["settled_objects"]["Plate_A1"]
    center=np.asarray(actual["position_m"])
    rotation=Rotation.from_quat(actual["orientation_xyzw"])
    axis=rotation.apply([0,0,1])
    top=center+.010*axis
    y,x=np.nonzero(depth>0)
    d=depth[y,x]
    xyz=np.stack([(x-cx)*d/fx,(y-cy)*d/fy,d,np.ones_like(d)],axis=1)
    hits=(xyz @ optical_to_layout.T)[:,:3]
    delta=hits-top
    residual=delta @ axis
    # Interior only; selection by projected plate footprint, independent of measured depth.
    rays=xyz[:,:3]/d[:,None] @ optical_to_layout[:3,:3].T
    origin=optical_to_layout[:3,3]
    denominator=rays @ axis
    with np.errstate(divide="ignore",invalid="ignore"):
        travel=((top-origin) @ axis)/denominator
    predicted=origin+rays*travel[:,None]
    sample=(np.linalg.norm(predicted-top,axis=1)<.09)&(travel>0)
    if sample.sum()<20: raise ValueError("too few valid plate-interior samples")
    az=np.abs(residual[sample])
    return dict(instance=m["instance_id"],ring_in_image_fraction=float(inside.mean()),
       ring_median_pixel_error=float(np.median(distances)),ring_p95_pixel_error=float(np.percentile(distances,95)),
       plate_depth_samples=int(sample.sum()),plate_normal_error_median_mm=float(np.median(az)*1000),
       plate_normal_error_p95_mm=float(np.percentile(az,95)*1000),
       registered_fraction=float((depth>0).mean()))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("folder",type=Path)
    ap.add_argument("--output",type=Path)
    args=ap.parse_args()
    data=json.dumps(check(args.folder),indent=2,allow_nan=False)
    if args.output: args.output.write_text(data+"\n")
    print(data)
