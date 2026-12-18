"""Causal DROID frontend using only RGB-predicted depth; no future-frame terminate()."""

from __future__ import annotations
from pathlib import Path
import gc
import sys
from types import SimpleNamespace
import numpy as np
from .contracts import Geometry
from .geometry import RGBMetricPnP,base_from_camera,camera_intrinsics


class DroidGeometry:
    def __init__(self,config,depth):
        import torch
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"third_party/DROID-SLAM/droid_slam"))
        from droid import Droid
        self.Droid,self.torch,self.config=Droid,torch,config
        self.bootstrap=RGBMetricPnP(config,depth)
        self.extrinsic=base_from_camera(config["camera"])
        k=camera_intrinsics(config["camera"])
        self.intrinsics=torch.tensor([k[0,0],k[1,1],k[0,2],k[1,2]],dtype=torch.float32)*.5
        self.args=SimpleNamespace(weights=str(Path(__file__).parent/"weights/droid.pth"),
            image_size=[240,320],buffer=512,stereo=False,disable_vis=True,
            filter_thresh=.5,warmup=4,beta=.3,keyframe_thresh=2.4,
            frontend_thresh=16.,frontend_window=25,frontend_radius=2,frontend_nms=1,
            backend_thresh=22.,backend_radius=2,backend_nms=3,upsample=False)
        self.droid=None
        self.reset()

    def reset(self):
        if self.droid is not None:
            self.droid=None;gc.collect();self.torch.cuda.empty_cache()
        self.bootstrap.reset()
        self.droid=self.Droid(self.args)

    def step(self,observation):
        import cv2
        result=self.bootstrap.step(observation)
        if not np.isfinite(result.depth_m).any(): return result
        image=cv2.resize(observation.rgb,(320,240),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
        image=self.torch.from_numpy(image).permute(2,0,1)[None]
        depth=cv2.resize(np.nan_to_num(result.depth_m,nan=0.),(320,240),interpolation=cv2.INTER_NEAREST)
        self.droid.track(observation.time_s,image,depth=self.torch.from_numpy(depth),intrinsics=self.intrinsics)
        if not self.droid.frontend.is_initialized:
            return result
        import lietorch
        count=self.droid.video.counter.value
        if count>=self.args.buffer-1: raise RuntimeError("DROID keyframe buffer exhausted")
        optical_from_current=lietorch.SE3(self.droid.video.poses[count-1]).inv().matrix().float().cpu().numpy()
        camera=self.extrinsic @ optical_from_current
        base=camera @ np.linalg.inv(self.extrinsic)
        if not np.isfinite(base).all(): return Geometry(result.depth_m,result.map_from_camera,result.map_from_base,False,0,"rgb_droid")
        # Fixed planar chassis model, without simulator pose or IMU.
        yaw=np.arctan2(base[1,0],base[0,0]);c,s=np.cos(yaw),np.sin(yaw)
        base[:3,:3]=[[c,-s,0],[s,c,0],[0,0,1]];base[2,3]=0.
        camera=base @ self.extrinsic
        return Geometry(result.depth_m,camera,base,result.tracked,result.inliers,"rgb_droid")
