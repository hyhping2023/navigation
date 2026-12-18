"""Run inside Isaac Kit: static RTX optical previews, without navigation or physics."""
import asyncio
import json
import math
import os
import time
import traceback
from pathlib import Path


async def run():
    import carb
    import numpy as np
    import omni.kit.app
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from PIL import Image
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    out = Path(os.environ['FEMTO_PREVIEW_OUTPUT'])
    cfg = json.loads((out/'manifest.json').read_text())
    def write(name, data): (out/name).write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')
    started = time.time(); app = omni.kit.app.get_app()
    def matrix(pitch):
        p=math.radians(pitch)
        return Gf.Matrix4d(0,-1,0,0, math.sin(p),0,math.cos(p),0, -math.cos(p),0,math.sin(p),0, .13,0,.98,1)
    def array(value):
        if isinstance(value, dict): value=value['data']
        return value.numpy() if hasattr(value,'numpy') else np.asarray(value)
    try:
        write('progress.json', {'status':'loading'})
        for _ in range(30): await app.next_update_async()
        timeline=omni.timeline.get_timeline_interface(); timeline.stop(); timeline.commit()
        context=omni.usd.get_context(); ok,error=await context.open_stage_async(cfg['scene'])
        if not ok: raise RuntimeError(error)
        stage=context.get_stage(); stage.SetEditTarget(stage.GetSessionLayer())
        if stage.GetCompositionErrors(): raise RuntimeError(str(stage.GetCompositionErrors()))
        # No dynamics or controls are executed in this optical layout study.
        for prim in list(stage.Traverse()):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI): UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI): prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            if prim.IsA(UsdPhysics.Joint): prim.SetActive(False)
        settings=carb.settings.get_settings()
        for k,v in [('/rtx/rendermode','RealTimePathTracing'),('/rtx/post/tonemap/op',4),('/rtx/post/tonemap/filmIso',200),('/rtx/rtpt/maxBounces',3),('/rtx/post/aa/op',0),('/app/runLoops/main/rateLimitEnabled',False)]: settings.set(k,v)
        rep.orchestrator.set_capture_on_play(False)
        rgb_product=rep.create.render_product(cfg['mount']+'/RGB',(1280,720))
        depth_product=rep.create.render_product(cfg['mount']+'/Depth',(512,512))
        rgb=rep.AnnotatorRegistry.get_annotator('rgb'); rgb.attach(rgb_product)
        depth=rep.AnnotatorRegistry.get_annotator('distance_to_image_plane'); depth.attach(depth_product)
        depth_rgb=rep.AnnotatorRegistry.get_annotator('rgb'); depth_rgb.attach(depth_product)
        products=[rgb_product,depth_product]
        for product in products:
            p=stage.GetPrimAtPath(str(product.path)); p.ApplyAPI('OmniRtxPostDebugSettingsAPI_1'); p.GetAttribute('omni:rtx:post:aa:op').Set('none')
        for _ in range(80): await app.next_update_async()
        async def render():
            await rep.orchestrator.step_async(delta_time=0.,rt_subframes=4,pause_timeline=True)
        await render(); await render()
        root=UsdGeom.Xformable(stage.GetPrimAtPath('/World/L1Air'))
        root.ClearXformOpOrder(); move=root.AddTranslateOp(); yawop=root.AddRotateZOp()
        base=UsdGeom.Xformable(stage.GetPrimAtPath(cfg['base'])); base.ClearXformOpOrder(); base.AddTranslateOp().Set(Gf.Vec3d(0,0,0))
        # Base geometry remains fixed; only the static robot pose and sensor pitch vary.
        rgb_xform=UsdGeom.Xformable(stage.GetPrimAtPath(cfg['mount']+'/RGB')).GetOrderedXformOps()[0]
        depth_xform=UsdGeom.Xformable(stage.GetPrimAtPath(cfg['mount']+'/Depth')).GetOrderedXformOps()[0]
        device=UsdGeom.Xformable(stage.GetPrimAtPath(cfg['mount']+'/DeviceProxy'))
        device_rotate=next(op for op in device.GetOrderedXformOps() if op.GetOpType()==UsdGeom.XformOp.TypeRotateY)
        (out/'frames').mkdir(exist_ok=True); records=[]
        yy,xx=np.mgrid[:512,:512]; circle=((xx+0.5-256)**2+(yy+0.5-256)**2)<=256**2
        for pose in cfg['poses']:
            move.Set(Gf.Vec3d(*pose['xy'],0)); yawop.Set(math.degrees(pose['yaw']))
            for pitch in cfg['comparison_depth_pitch_deg']:
                rgb_xform.Set(matrix(pitch-6)); depth_xform.Set(matrix(pitch)); device_rotate.Set(float(pitch-6))
                for _ in range(8): await app.next_update_async()
                await render(); await render()
                color=array(rgb.get_data())[...,:3].astype(np.uint8).copy()
                z=array(depth.get_data()).squeeze().astype(np.float32).copy()
                wide=array(depth_rgb.get_data())[...,:3].astype(np.uint8).copy()
                if color.shape!=(720,1280,3) or z.shape!=(512,512) or color.mean()<3: raise RuntimeError('Invalid rendered frame '+str(color.shape))
                valid=circle & np.isfinite(z) & (z>=.25) & (z<=2.88)
                name=f"{pose['id']}_d{pitch}"
                Image.fromarray(color).save(out/'frames'/f'{name}_rgb.png')
                mm=np.zeros(z.shape,np.uint16); mm[valid]=np.rint(z[valid]*1000).astype(np.uint16)
                Image.fromarray(mm).save(out/'frames'/f'{name}_depth_mm.png')
                wide[~valid]=0; Image.fromarray(wide).save(out/'frames'/f'{name}_wide_preview.png')
                np.save(out/'frames'/f'{name}_raw_z.npy',z)
                records.append({'id':name,'pose':pose,'depth_pitch_deg':pitch,'rgb_pitch_deg':pitch-6,'rgb_mean':float(color.mean()),'valid_depth_fraction':float(valid.mean()),'rgb':f'frames/{name}_rgb.png','depth_mm':f'frames/{name}_depth_mm.png','wide_preview':f'frames/{name}_wide_preview.png'})
                write('progress.json',{'status':'rendering','done':len(records),'total':len(cfg['poses'])*len(cfg['comparison_depth_pitch_deg']),'last':name})
        # Orthographic and close-up mounting views use the same robot mesh and bracket.
        rgb_xform.Set(matrix(14)); depth_xform.Set(matrix(20)); device_rotate.Set(14.)
        move.Set(Gf.Vec3d(1,1,0)); yawop.Set(0.)
        for path in ['/World/Students','/World/Workstations']:
            stage.GetPrimAtPath(path).SetActive(False)
        stage.GetPrimAtPath('/World/Room').SetActive(False)
        floor=UsdGeom.Cube.Define(stage,'/World/FemtoInspectionFloor')
        floor.CreateSizeAttr(1);floor.AddTranslateOp().Set(Gf.Vec3d(1,1,-.01))
        floor.AddScaleOp().Set(Gf.Vec3d(12,12,.02));floor.CreateDisplayColorAttr([Gf.Vec3f(.55,.59,.58)])
        for _ in range(10): await app.next_update_async()
        await render(); await render()
        neutral_z=array(depth.get_data()).squeeze().astype(np.float32).copy()
        valid=circle & np.isfinite(neutral_z) & (neutral_z>=.25) & (neutral_z<=2.88)
        fx=256/math.tan(math.radians(60))
        nx=(xx+.5-256)/fx; ny=(yy+.5-256)/fx
        pitch=math.radians(20)
        world_height=.98-neutral_z*(math.sin(pitch)+ny*math.cos(pitch))
        forward=.13+neutral_z*(math.cos(pitch)-ny*math.sin(pitch))
        lateral=-neutral_z*nx
        self_mask=valid & (world_height>.03)
        near_axis_floor=valid & (np.abs(world_height)<.02) & (np.abs(lateral)<.025)
        Image.fromarray(self_mask.astype(np.uint8)*255).save(out/'self_occlusion_d20_mask.png')
        neutral=array(depth_rgb.get_data())[...,:3].astype(np.uint8).copy()
        neutral[~valid]=0; neutral[self_mask]=[220,55,160]
        Image.fromarray(neutral).save(out/'self_occlusion_d20_preview.png')
        np.save(out/'self_occlusion_raw_z.npy',neutral_z)
        write('self_occlusion.json',{'scope':'nominal circular-pinhole ray reconstruction in static robot-and-floor-only scene',
            'body_pixels_above_floor_3cm':int(self_mask.sum()),'valid_depth_pixels':int(valid.sum()),
            'nearest_rendered_floor_x_base_near_axis_m':float(forward[near_axis_floor].min()) if near_axis_floor.any() else None,
            'ground_axis_band_half_width_m':.025,'clearance_or_motion_certified':False})
        inspections=[]
        for name in ['Front','Side','MountDetail','ThreeQuarter']:
            product=rep.create.render_product(cfg['base']+'/FemtoInspection/'+name,(1280,960))
            annotator=rep.AnnotatorRegistry.get_annotator('rgb'); annotator.attach(product)
            for _ in range(10): await app.next_update_async()
            await render(); await render()
            color=array(annotator.get_data())[...,:3].astype(np.uint8).copy()
            Image.fromarray(color).save(out/(name.lower()+'.png'))
            inspections.append(name.lower()+'.png'); annotator.detach(product); product.destroy()
        write('render_records.json',records)
        write('completion_receipt.json',{'status':'complete','renderer':'Isaac Sim native RTX','static_rgb_depth_pairs':len(records),'mount_inspection_views':inspections,'physical_time_advanced_s':0,'navigation_runs':0,'real_device_frames':0,'hardware_distortion_simulated':False,'wall_seconds':time.time()-started})
        write('progress.json',{'status':'complete'})
    except Exception:
        write('failure.json',{'error':traceback.format_exc(),'wall_seconds':time.time()-started}); print(traceback.format_exc(),flush=True)
    finally:
        app.post_quit()


import builtins
if not getattr(builtins,'_femto_mount_preview_started',False):
    builtins._femto_mount_preview_started=True
    asyncio.ensure_future(run())
