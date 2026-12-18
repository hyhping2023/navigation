"""Independent known-plane calibration of the ideal RTX depth proxy."""
import asyncio
import json
import os
from pathlib import Path
import traceback


async def calibrate():
    import numpy as np
    import carb
    import omni.kit.app
    import omni.usd
    import omni.replicator.core as rep
    from pxr import UsdGeom,Gf
    root=Path(os.environ['DEPTH_V2_CALIBRATION_OUTPUT'])
    app=omni.kit.app.get_app()
    def write(name,data):(root/name).write_text(json.dumps(data,indent=2)+'\n')
    try:
        write('progress.json',dict(status='creating_independent_known_plane_scene'))
        context=omni.usd.get_context();await context.new_stage_async();stage=context.get_stage()
        UsdGeom.SetStageMetersPerUnit(stage,1.)
        UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
        settings=carb.settings.get_settings()
        for key,value in [('/rtx/rendermode','RayTracedLighting'),('/rtx/post/aa/op',0),
                          ('/app/runLoops/main/rateLimitEnabled',False)]:settings.set(key,value)
        fx=147.80166891254424;aperture=36.;width=512
        camera=UsdGeom.Camera.Define(stage,'/World/CalibrationCamera')
        camera.CreateFocalLengthAttr(fx/width*aperture)
        camera.CreateHorizontalApertureAttr(aperture);camera.CreateVerticalApertureAttr(aperture)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.01,100.))
        plane=UsdGeom.Cube.Define(stage,'/World/KnownSolidPlane');plane.CreateSizeAttr(1.)
        xf=UsdGeom.Xformable(plane.GetPrim());translation=xf.AddTranslateOp();rotation=xf.AddRotateXYZOp()
        xf.AddScaleOp().Set(Gf.Vec3f(40.,40.,.01))
        product=rep.create.render_product(str(camera.GetPath()),(512,512))
        depth=rep.AnnotatorRegistry.get_annotator('distance_to_image_plane');depth.attach(product)
        for _ in range(12):await app.next_update_async()
        u,v=np.meshgrid(np.arange(512)+.5,np.arange(512)+.5)
        directions=np.stack(((u-256)/fx,-(v-256)/fx,-np.ones_like(u)),axis=-1)
        records=[]
        fitting=[(r,x,y,'fit') for r in [.25,.4,.7,1.,1.5,2.,2.88]
                 for x,y in [(0,0),(20,0),(-20,0),(0,20),(0,-20)]]
        heldout=[(r,x,y,'heldout') for r in [.3,.55,.9,1.3,1.8,2.5]
                 for x,y in [(10,10),(-10,15)]]
        for ordinal,(distance,ax,ay,split) in enumerate(fitting+heldout):
            x,y=np.deg2rad([ax,ay]);rx=np.array([[1,0,0],[0,np.cos(x),-np.sin(x)],[0,np.sin(x),np.cos(x)]])
            ry=np.array([[np.cos(y),0,np.sin(y)],[0,1,0],[-np.sin(y),0,np.cos(y)]])
            normal=(ry@rx)[:,2];surface=np.array([0.,0.,-distance]);center=surface-normal*.005
            translation.Set(Gf.Vec3d(*center));rotation.Set(Gf.Vec3f(ax,ay,0))
            await rep.orchestrator.step_async(delta_time=0.,rt_subframes=1,pause_timeline=False)
            await rep.orchestrator.step_async(delta_time=0.,rt_subframes=1,pause_timeline=False)
            raw=depth.get_data();raw=raw.numpy() if hasattr(raw,'numpy') else np.asarray(raw)
            raw=np.asarray(raw).squeeze().astype(np.float32)
            denominator=directions@normal
            expected=(surface@normal)/denominator
            mask=(denominator<-.05)&(expected>=.25)&(expected<=2.88)&np.isfinite(raw)&(raw>0)
            error=abs(raw[mask].astype(float)-expected[mask])
            if not len(error):raise RuntimeError('Calibration frame contains no known valid target depths')
            np.save(root/f'depth_{ordinal:03d}.npy',raw)
            records.append(dict(sequence=ordinal,distance_m=distance,rotate_x_deg=ax,rotate_y_deg=ay,
                split=split,valid_pixels=int(mask.sum()),maximum_error_m=float(error.max()),
                p999_error_m=float(np.percentile(error,99.9))))
            write('progress.json',dict(status='calibrating',frames=len(records),last=records[-1]))
        # A declared simulation-only error bound, checked on distinct heldout
        # ranges/angles. It has no authority for a physical Femto sensor.
        constant=.001;quadratic=.0001
        fit_max=max(r['maximum_error_m'] for r in records if r['split']=='fit')
        hold_max=max(r['maximum_error_m'] for r in records if r['split']=='heldout')
        result=dict(scope='independent_ideal_RTX_proxy_calibration_not_hardware_sensor_calibration',
            renderer='RayTracedLighting',depth_annotator='distance_to_image_plane',
            added_sensor_noise=False,temporal_antialiasing=False,camera_resolution=[512,512],
            nominal_fx_px=fx,depth_interval_m=[.25,2.88],
            proposed_depth_error_constant_m=constant,proposed_depth_error_quadratic_m=quadratic,
            fit_maximum_error_m=fit_max,heldout_maximum_error_m=hold_max,
            passed=bool(fit_max<constant and hold_max<constant),
            physical_sensor_accepted=False,navigation_executions=0,records=records)
        stage.GetRootLayer().Export(str(root/'calibration_scene.usda'))
        write('calibration.json',result);write('completion.json',dict(completed=True,passed=result['passed']))
    except Exception:
        write('failure.json',dict(error=traceback.format_exc()));print(traceback.format_exc(),flush=True)
    finally:app.post_quit()


asyncio.ensure_future(calibrate())
