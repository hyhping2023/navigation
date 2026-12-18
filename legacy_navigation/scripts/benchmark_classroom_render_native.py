"""Lighting-preserving renderer ablations; executed only inside SimulationApp."""
import asyncio
import json
import os
from pathlib import Path
import time
import traceback


async def benchmark():
    import carb
    import numpy as np
    import omni.kit.app
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from PIL import Image
    from pxr import Gf, UsdGeom, UsdLux, UsdPhysics

    out = Path(os.environ['CLASSROOM_RENDER_OUTPUT'])
    job = json.loads((out / 'job.json').read_text())
    profile = job['profile']

    def write(name, value):
        path = out / name
        temporary = path.with_name('.' + path.name + '.tmp')
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
        temporary.replace(path)

    def status(name, **kw):
        write('progress.json', dict(status=name, **kw))

    def stats(values):
        a = np.asarray(values, dtype=float)
        return dict(count=len(a), mean_ms=float(a.mean() * 1000),
                    median_ms=float(np.median(a) * 1000), p95_ms=float(np.percentile(a, 95) * 1000),
                    throughput_hz=float(1 / a.mean()))

    try:
        status('opening_stage')
        app = omni.kit.app.get_app()
        if app.get_extension_manager().is_extension_enabled('isaacsim.robot.policy.examples'):
            raise RuntimeError('Unused remote-asset robot examples must be excluded in this round')
        context = omni.usd.get_context()
        timeline = omni.timeline.get_timeline_interface()
        timeline.stop()
        timeline.set_auto_update(False)
        started = time.perf_counter()
        ok, error = await context.open_stage_async(job['scene'])
        if not ok:
            raise RuntimeError(str(error))
        open_s = time.perf_counter() - started
        stage = context.get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        if stage.GetCompositionErrors():
            raise RuntimeError(str(stage.GetCompositionErrors()))
        lights = [p for p in stage.Traverse() if p.HasAPI(UsdLux.LightAPI)]
        if len(lights) != 17 or any(
            str(UsdGeom.Imageable(p).ComputeVisibility()) == 'invisible'
            or float(p.GetAttribute('inputs:intensity').Get() or 0) <= 0
            or float(p.GetAttribute('inputs:exposure').Get() or 0) != 4.
            for p in lights
        ):
            raise RuntimeError('Expected exactly 17 original emitting lights at +4EV')
        # Kit creates its own editor camera in the session layer; it is not an input-scene camera.
        preexisting_cameras = [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdGeom.Camera)]
        if any(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in stage.Traverse()) or any(
            path.startswith('/World/') for path in preexisting_cameras
        ):
            raise RuntimeError('Clean scene has dynamic bodies or pre-existing World cameras: ' + str(preexisting_cameras))
        poses = job['poses']
        transforms = []
        camera_parameters = []
        for name, aspect, focal, resolution in [
            ('RGB', 16 / 9, 24., profile['rgb_resolution']), ('Depth', 1., 18., [512, 512])
        ]:
            cam = UsdGeom.Camera.Define(stage, '/World/RenderBenchmark/' + name)
            cam.CreateHorizontalApertureAttr(36.)
            cam.CreateVerticalApertureAttr(36. / aspect)
            cam.CreateFocalLengthAttr(focal)
            cam.CreateClippingRangeAttr(Gf.Vec2f(.05, 50.))
            transforms.append(cam.AddTransformOp())
            w, h = resolution
            camera_parameters.append(dict(name=name, resolution=resolution, horizontal_aperture=36.,
                vertical_aperture=36. / aspect, focal_length=focal,
                fx_pixels=w * focal / 36., fy_pixels=h * focal / (36. / aspect),
                cx_pixels=w / 2., cy_pixels=h / 2., clipping_range_m=[.05, 50.]))

        def pose(index):
            p = poses[index]
            matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*p['eye']), Gf.Vec3d(*p['target']), Gf.Vec3d(0, 0, 1)).GetInverse()
            for op in transforms:
                op.Set(matrix)

        pose(0)
        rep.orchestrator.set_capture_on_play(False)
        products = [rep.create.render_product('/World/RenderBenchmark/RGB', tuple(profile['rgb_resolution'])),
                    rep.create.render_product('/World/RenderBenchmark/Depth', (512, 512))]
        rgb = rep.AnnotatorRegistry.get_annotator('rgb')
        depth = rep.AnnotatorRegistry.get_annotator('distance_to_image_plane')
        rgb.attach(products[0])
        depth.attach(products[1])
        settings = carb.settings.get_settings()
        # Product initialization can reapply defaults: finish it before applying the tested settings.
        for _ in range(4):
            await rep.orchestrator.step_async(delta_time=0., rt_subframes=2, pause_timeline=False)
            rgb.get_data()
            depth.get_data()
        before = dict(renderer=settings.get('/rtx/rendermode'), aa=settings.get('/rtx/post/aa/op'))
        for key, value in [('/rtx/rendermode', profile['renderer']), ('/rtx/post/aa/op', profile['aa']),
                           ('/rtx/post/tonemap/op', 4), ('/rtx/post/tonemap/filmIso', 200),
                           ('/app/runLoops/main/rateLimitEnabled', False), ('/renderer/multiGpu/enabled', False)]:
            settings.set(key, value)
        from omni.kit.viewport.utility import get_active_viewport
        viewport = get_active_viewport()
        if viewport is not None:
            viewport.updates_enabled = not profile.get('disable_viewport_updates', False)
        viewport_state = dict(present=viewport is not None,
            updates_enabled=bool(viewport.updates_enabled) if viewport is not None else None)
        if profile.get('disable_viewport_updates') and viewport is not None and viewport.updates_enabled:
            raise RuntimeError('Default viewport still rendering')

        def actual():
            return dict(renderer=settings.get('/rtx/rendermode'), aa=settings.get('/rtx/post/aa/op'))

        def check_settings():
            value = actual()
            if value != dict(renderer=profile['renderer'], aa=profile['aa']):
                raise RuntimeError('Renderer configuration changed: ' + str(value))
            return value

        def array(a):
            return a.numpy() if hasattr(a, 'numpy') else np.asarray(a)

        async def capture(view):
            start = time.perf_counter()
            pose(view)
            posed = time.perf_counter()
            await rep.orchestrator.step_async(delta_time=0., rt_subframes=profile['subframes'], pause_timeline=False)
            rendered = time.perf_counter()
            color = array(rgb.get_data())
            distance = array(depth.get_data()).squeeze()
            done = time.perf_counter()
            check_settings()
            w, h = profile['rgb_resolution']
            if color.shape != (h, w, 4) or distance.shape != (512, 512):
                raise RuntimeError('Unexpected camera buffer dimensions')
            return color, distance, [done - start, posed - start, rendered - posed, done - rendered]

        status('render_warmup', profile=profile['id'])
        for i in range(job['warm_frames']):
            await capture((i // 8) % 4)
        effective = check_settings()
        samples = []
        quality = []
        references = {}
        status('measuring', frames=0)
        for i in range(job['render_frames']):
            view = i // (job['render_frames'] // 4)
            color, distance, timings = await capture(view)
            samples.append(timings)
            valid = np.isfinite(distance) & (distance > .05) & (distance < 50.)
            quality.append(dict(view=view, valid_depth_fraction=float(valid.mean()),
                                rgb_mean=float(color[:, :, :3].mean())))
            if i % (job['render_frames'] // 4) == 0:
                references[(view, 'first')] = (color[:, :, :3].copy(), distance.copy())
            if (i + 1) % (job['render_frames'] // 4) == 0:
                references[(view, 'settled')] = (color[:, :, :3].copy(), distance.copy())
                status('measuring', frames=i + 1)
        # Switch poses on every capture; compare against a settled image at the same pose.
        # These diagnostic captures are excluded from speed statistics.
        freshness = []
        for view in [2, 0, 3, 1, 3, 0, 2, 1]:
            _, distance, _ = await capture(view)
            reference = references[(view, 'settled')][1]
            valid = np.isfinite(distance) & np.isfinite(reference) & (distance > .05) & (reference > .05)
            delta = np.abs(distance[valid] - reference[valid])
            freshness.append(dict(view=view, common_valid_fraction=float(valid.mean()),
                depth_p99_difference_m=float(np.percentile(delta, 99)), depth_max_difference_m=float(delta.max()),
                fraction_difference_above_2cm=float((delta > .02).mean())))
        for (view, phase), (color, distance) in references.items():
            Image.fromarray(color).save(out / f'view_{view}_{phase}_rgb.png')
            np.save(out / f'view_{view}_{phase}_depth.npy', distance)
            valid = np.isfinite(distance) & (distance > .05) & (distance < 50.)
            gray = np.zeros(distance.shape, dtype=np.uint8)
            gray[valid] = np.clip(distance[valid] / 10. * 255, 0, 255).astype(np.uint8)
            Image.fromarray(gray).save(out / f'view_{view}_{phase}_depth.png')
        if min(q['valid_depth_fraction'] for q in quality) < .5 or min(q['rgb_mean'] for q in quality) < 2.:
            raise RuntimeError('Black camera image or insufficient valid depth')
        if max(q['fraction_difference_above_2cm'] for q in freshness) > .001:
            raise RuntimeError('Pose changes returned stale or inconsistent depth')
        names = ['total', 'pose', 'render_wait', 'readback']
        timing = {name: stats([row[i] for row in samples]) for i, name in enumerate(names)}
        write('result.json', dict(passed=True, profile=profile, repeat=job['repeat'], scene=job['scene'],
            variant=job['variant'], stage_open_s=open_s, timing=timing, samples_s=samples,
            actual_after_product_initialization=before, effective=effective,
            setting_checks=job['warm_frames'] + job['render_frames'] + 9,
            camera_parameters=camera_parameters, kit_session_cameras=preexisting_cameras,
            viewport=viewport_state,
            quality=quality, pose_freshness=freshness,
            light_count=17, light_exposure_ev=4., physical_steps=0, navigation_runs=0, model_calls=0,
            scope='Static lit-scene RGB-D capture components, including CPU readback; no navigation'))
        status('complete', passed=True)
    except Exception:
        write('failure.json', dict(error=traceback.format_exc(), profile=profile))
        print(traceback.format_exc(), flush=True)
        status('failed', passed=False)


asyncio.ensure_future(benchmark())
