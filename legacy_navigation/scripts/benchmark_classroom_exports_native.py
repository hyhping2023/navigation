"""Run one lit, matched scene benchmark inside a fresh Isaac Kit process."""
import asyncio
import importlib.util
import json
import os
from pathlib import Path
import time
import traceback


async def benchmark():
    import carb
    import numpy as np
    import omni.kit.app
    import omni.physx
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from PIL import Image
    from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdUtils

    out=Path(os.environ['CLASSROOM_BENCH_OUTPUT'])
    job=json.loads((out/'job.json').read_text())
    root=Path(job['workspace']); report=out.parent
    app=omni.kit.app.get_app(); result={}
    def write(name,value):
        path=out/name;temporary=path.with_name('.'+path.name+'.tmp')
        temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temporary.replace(path)
    def status(name,**kw):write('progress.json',dict(status=name,**kw))
    def stats(samples):
        a=np.asarray(samples,dtype=float)
        return dict(count=len(a),mean_ms=float(a.mean()*1000),median_ms=float(np.median(a)*1000),
            p95_ms=float(np.percentile(a,95)*1000),p99_ms=float(np.percentile(a,99)*1000),
            total_s=float(a.sum()),throughput_hz=float(len(a)/a.sum()))
    sim=None;subscription=None
    try:
        status('audit_and_prepare' if job['audit'] else 'opening_stage')
        if job['audit']:
            spec=importlib.util.spec_from_file_location('classroom_audit',report/'source/audit_classroom_exports.py')
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            module.audit_and_prepare(root,report,job.get('light_exposure_offset_ev',0.))
        if job.get('preflight_only'):
            write('result.json',dict(passed=True,scope='asset audit and matched layer preparation only'))
            status('complete',passed=True)
            return
        audit=json.loads((report/'asset_audit.json').read_text())
        context=omni.usd.get_context()
        timeline=omni.timeline.get_timeline_interface();timeline.stop();timeline.set_auto_update(False)
        settings=carb.settings.get_settings()
        for key,value in [('/rtx/rendermode','RayTracedLighting'),('/rtx/post/aa/op',0),
            ('/rtx/post/tonemap/op',4),('/rtx/post/tonemap/filmIso',200),
            ('/app/runLoops/main/rateLimitEnabled',False),('/renderer/multiGpu/enabled',False)]:
            settings.set(key,value)
        start=time.perf_counter()
        ok,error=await context.open_stage_async(str(report/f'{job["variant"]}_matched.usda'))
        open_s=time.perf_counter()-start
        if not ok:raise RuntimeError(str(error))
        stage=context.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
        if stage.GetCompositionErrors():raise RuntimeError(str(stage.GetCompositionErrors()))
        lights=[p for p in stage.Traverse() if p.HasAPI(UsdLux.LightAPI)]
        if len(lights)!=17 or any(str(UsdGeom.Imageable(p).ComputeVisibility())=='invisible' for p in lights):
            raise RuntimeError('Original 17 classroom lights are not all enabled')
        if sum(p.IsA(UsdPhysics.Scene) for p in stage.Traverse())!=1:
            raise RuntimeError('Benchmark needs one physics scene')
        for _ in range(8):await app.next_update_async()
        status('physics_attach')
        ticks=[]
        subscription=omni.physx.get_physx_interface().subscribe_physics_step_events(lambda dt:ticks.append(float(dt)))
        sim=omni.physx.get_physx_simulation_interface()
        stage_id=UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
        if stage_id<0:stage_id=UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
        started=time.perf_counter();sim.attach_stage(stage_id);attach_s=time.perf_counter()-started
        dt=1/120; now=0.
        for _ in range(120):sim.simulate(dt,now);sim.fetch_results();now+=dt
        physics=[];before=len(ticks)
        for _ in range(job['physics_steps']):
            start=time.perf_counter();sim.simulate(dt,now);sim.fetch_results();physics.append(time.perf_counter()-start);now+=dt
        observed=len(ticks)-before
        if observed!=job['physics_steps'] or any(abs(t-dt)>1e-6 for t in ticks[before:]):
            raise RuntimeError(f'Unexpected physics steps: requested{job["physics_steps"]}, observed{observed}')
        query=omni.physx.get_physx_scene_query_interface()
        eye=audit['cameras'][0]['eye']
        floor_hit=query.raycast_closest((eye[0],eye[1],.3),(0,0,-1),1.)
        if not floor_hit.get('hit') or abs(float(floor_hit['position'][2]))>.02:
            raise RuntimeError('Common classroom floor collision check failed: '+str(floor_hit))
        sim.detach_stage();sim=None;subscription=None
        status('render_warmup')
        rep.orchestrator.set_capture_on_play(False)
        product=rep.create.render_product('/World/BenchmarkCamera/RGB',(1280,720))
        depth_product=rep.create.render_product('/World/BenchmarkCamera/Depth',(512,512))
        rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach(product)
        depth=rep.AnnotatorRegistry.get_annotator('distance_to_image_plane');depth.attach(depth_product)
        transforms=[UsdGeom.Xformable(stage.GetPrimAtPath('/World/BenchmarkCamera/'+n)).GetOrderedXformOps()[0]
                    for n in ('RGB','Depth')]
        def pose(index):
            p=audit['cameras'][index]
            transform=Gf.Matrix4d().SetLookAt(Gf.Vec3d(*p['eye']),Gf.Vec3d(*p['target']),Gf.Vec3d(0,0,1)).GetInverse()
            for op in transforms:op.Set(transform)
        def array(a):return a.numpy() if hasattr(a,'numpy') else np.asarray(a)
        warm_started=time.perf_counter()
        for i in range(job['warm_frames']):
            pose((i//4)%4)
            await rep.orchestrator.step_async(delta_time=0.,rt_subframes=job['subframes'],pause_timeline=False)
            rgb.get_data();depth.get_data()
        warm_s=time.perf_counter()-warm_started
        samples=[];images=[];saved=set();quality=[]
        status('measuring_rgbd',frames=0)
        for i in range(job['render_frames']):
            view=(i//(job['render_frames']//4))%4
            start=time.perf_counter();pose(view)
            await rep.orchestrator.step_async(delta_time=0.,rt_subframes=job['subframes'],pause_timeline=False)
            color=array(rgb.get_data());distance=array(depth.get_data()).squeeze()
            end=time.perf_counter();samples.append(end-start)
            if color.shape!=(720,1280,4) or distance.shape!=(512,512):
                raise RuntimeError(f'Unexpected camera buffers: {color.shape}, {distance.shape}')
            valid=np.isfinite(distance)&(distance>.05)&(distance<50.)
            quality.append(dict(view=view,rgb_mean=float(color[:,:,:3].mean()),
                valid_depth_fraction=float(valid.mean()),depth_median_m=float(np.median(distance[valid])) if valid.any() else None))
            if view not in saved:
                saved.add(view);images.append((view,np.array(color[:,:,:3]),np.array(distance)))
            if (i+1)%20==0:status('measuring_rgbd',frames=i+1)
        for view,color,distance in images:
            Image.fromarray(color).save(out/f'view_{view}_rgb.png')
            np.save(out/f'view_{view}_depth.npy',distance)
            valid=np.isfinite(distance)&(distance>.05)&(distance<50.)
            gray=np.where(valid,np.clip(distance/10.,0,1)*255,0).astype(np.uint8)
            Image.fromarray(gray).save(out/f'view_{view}_depth.png')
        if min(q['valid_depth_fraction'] for q in quality)<.5 or min(q['rgb_mean'] for q in quality)<2.:
            raise RuntimeError('A camera view is black or has insufficient valid depth')
        result=dict(passed=True,variant=job['variant'],trial=job['trial'],stage_open_s=open_s,
            physics_attach_s=attach_s,physics=stats(physics),physics_requested_steps=job['physics_steps'],
            physics_observed_steps=observed,physics_dt_s=dt,physics_simulated_s=observed*dt,
            physics_rtf=(observed*dt)/sum(physics),floor_hit={k:str(v) for k,v in floor_hit.items()},
            render_warm_s=warm_s,rgbd=stats(samples),frame_samples_s=samples,physics_samples_s=physics,
            quality=quality,light_count=len(lights),lights_enabled=True,renderer=settings.get('/rtx/rendermode'),
            light_exposure_offset_ev=job.get('light_exposure_offset_ev',0.),
            light_exposure_ev=[float(p.GetAttribute('inputs:exposure').Get()) for p in lights],
            effective_antialiasing_setting=settings.get('/rtx/post/aa/op'),
            rgb_resolution=[1280,720],depth_resolution=[512,512],subframes=job['subframes'],
            static_colliders=10,dynamic_boxes=8,rendered_with_physics_paused=True,
            scope='Scene performance components; no navigation, no SAM inference, no real-time/hardware acceptance')
        write('result.json',result);status('complete',passed=True)
    except Exception:
        write('failure.json',dict(error=traceback.format_exc(),partial=result))
        print(traceback.format_exc(),flush=True);status('failed',passed=False)
    finally:
        if sim is not None:
            try:sim.detach_stage()
            except Exception:pass
        subscription=None
        if not job.get('standalone'):app.post_quit()


asyncio.ensure_future(benchmark())
