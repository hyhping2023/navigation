"""Two USD-calibrated on-rig cameras using the installed IsaacLab RTX render path."""
import json

import numpy as np

from rgbd import register_depth


class Femto:
    sizes = {"RGB": (640,364), "Depth": (512,512)}
    signals = {"RGB":"rgb", "Depth":"distance_to_image_plane"}

    def __init__(self, cameras):
        from pxr import UsdGeom
        from isaaclab.sensors.camera import CameraCfg
        from isaaclab.utils import instantiate
        from isaaclab_physx.renderers import IsaacRtxRendererCfg

        self.sensors = {}
        self.k = {}
        self.world = {}
        for name,cam in cameras.items():
            w,h = self.sizes[name]
            f = cam.GetFocalLengthAttr().Get()
            self.k[name] = [w*f/cam.GetHorizontalApertureAttr().Get(),
                            h*f/cam.GetVerticalApertureAttr().Get(), (w-1)/2, (h-1)/2]
            self.world[name] = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(cam.GetPrim()))
            self.sensors[name] = instantiate(CameraCfg(prim_path=str(cam.GetPath()),height=h,width=w,
                spawn=None,update_period=0,data_types=[self.signals[name]],renderer_cfg=IsaacRtxRendererCfg()))
        flip = np.diag([1,-1,-1,1])
        dock=cameras["RGB"].GetPrim().GetParent().GetParent()
        base_world=np.array(UsdGeom.XformCache().GetLocalToWorldTransform(dock))
        self.rgb_optical_to_base=((self.world["RGB"] @ np.linalg.inv(base_world)).T @ flip).tolist()
        self.d2r = flip @ (self.world["Depth"] @ np.linalg.inv(self.world["RGB"])).T @ flip

    def frames(self, sim, warmup=2):
        from isaaclab_physx.renderers.isaac_rtx_renderer_utils import ensure_isaac_rtx_render_update
        # The last (depth-only) sensor can disable global color in headless Kit.
        import carb
        carb.settings.get_settings().set_bool("/rtx/sdg/force/disableColorRender",False)
        for _ in range(warmup):
            sim.render()
            ensure_isaac_rtx_render_update(force=True)
            for cam in self.sensors.values():
                cam.update(1/60,force_recompute=True)
        def get(name):
            return self.sensors[name].data.output[self.signals[name]].torch[0].cpu().numpy().copy()
        rgb = get("RGB")[...,:3]
        dp = get("Depth").squeeze()
        if rgb.shape!=(364,640,3) or dp.shape!=(512,512):
            raise ValueError(f"Unexpected sensor shapes: {rgb.shape}, {dp.shape}")
        depth = np.where(np.isfinite(dp) & (dp>0) & (dp<=20),dp,0)
        aligned = register_depth(depth,self.k["Depth"],self.k["RGB"],self.d2r,rgb.shape[:2])
        return rgb.astype(np.uint8),depth,aligned

    def save(self, frames, folder):
        from PIL import Image
        rgb,depth,aligned = frames
        Image.fromarray(rgb).save(folder/"rgb.png")
        for name, a in (("depth",depth),("depth_registered",aligned)):
            Image.fromarray(np.rint(1000*a).astype(np.uint16)).save(folder/(name+".png"))
        meta = {"K_fx_fy_cx_cy":self.k,"depth_to_rgb_optical":self.d2r.tolist(),
                "rgb_optical_to_base":self.rgb_optical_to_base,"resolution_wh":self.sizes,"invalid_depth_mm":0,
                "usd_camera_to_world_row":{k:v.tolist() for k,v in self.world.items()},
                "depth_valid_fraction":float((depth>0).mean()),
                "registered_fraction":float((aligned>0).mean()),"rgb_std":float(rgb.std())}
        meta["nonempty"] = meta["registered_fraction"]>.01 and meta["rgb_std"]>1
        (folder/"calibration.json").write_text(json.dumps(meta,indent=2))
        return meta
