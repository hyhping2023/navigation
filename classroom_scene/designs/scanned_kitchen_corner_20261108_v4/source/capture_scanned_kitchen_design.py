"""Render an independent scanned-classroom design with the agreed EV6/ISO200 light setup."""
import asyncio
import json
import os
from pathlib import Path
import traceback

OUT = Path(os.environ['CLASSROOM_DESIGN_OUTPUT'])
JOB = json.loads((OUT / 'capture_job.json').read_text())
from isaacsim import SimulationApp

app = SimulationApp(dict(headless=True, active_gpu=JOB['gpu'], physics_gpu=0, multi_gpu=False,
    renderer='RealTimePathTracing', anti_aliasing=3, sync_loads=True, fast_shutdown=True,
    extra_args=['--/app/extensions/excluded/0=isaacsim.robot.policy.examples',
                '--/isaac/startup/ros_bridge_extension=', '--/plugins/carb.tasking.plugin/threadCount=8',
                '--/plugins/omni.tbb.globalcontrol/maxThreadCount=8', '--/app/settings/persistent=false']),
    experience='/home/ubuntu/isaacsim/_build/linux-x86_64/release/apps/isaacsim.exp.base.python.kit')


def write(name, value):
    path = OUT / name
    temporary = path.with_name('.' + path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


async def capture():
    try:
        import carb
        import numpy as np
        import omni.replicator.core as rep
        import omni.timeline
        import omni.usd
        from PIL import Image
        from pxr import Gf, UsdGeom, UsdLux
        timeline = omni.timeline.get_timeline_interface()
        timeline.stop()
        timeline.set_auto_update(False)
        layout = json.loads((OUT / 'layout.json').read_text())
        ok, error = await omni.usd.get_context().open_stage_async(layout['scene_paths']['isaac_sim'])
        if not ok:
            raise RuntimeError(str(error))
        stage = omni.usd.get_context().get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        assert not stage.GetCompositionErrors()
        lights = [p for p in stage.Traverse() if p.HasAPI(UsdLux.LightAPI)]
        assert len(lights) == 17 and all(p.GetAttribute('inputs:exposure').Get() == 6 for p in lights)
        camera_paths = []
        transforms = []
        for name, aspect, focal in [('RGB', 16 / 9, 24.), ('Depth', 1., 18.)]:
            camera = UsdGeom.Camera.Define(stage, '/World/DesignCapture/' + name)
            camera.CreateHorizontalApertureAttr(36.)
            camera.CreateVerticalApertureAttr(36. / aspect)
            camera.CreateFocalLengthAttr(focal)
            camera.CreateClippingRangeAttr(Gf.Vec2f(.05, 50.))
            transforms.append(camera.AddTransformOp())
            camera_paths.append(camera)
        origin, ex, ey = (np.array(layout['room'][key]) for key in ['origin_world_m', 'ex', 'ey'])
        def world(p):
            return origin + ex * p[0] + ey * p[1] + np.array([0, 0, p[2]])
        def pose(view):
            matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*world(view['eye'])), Gf.Vec3d(*world(view['target'])), Gf.Vec3d(0, 0, 1)).GetInverse()
            for camera, transform in zip(camera_paths, transforms):
                transform.Set(matrix)
                camera.GetFocalLengthAttr().Set(view.get('focal', 20))
        views = [
            dict(id='room', label='全教室／门侧与黑板', eye=[3.2, 5.9, 2.25], target=[4.6, .9, 1.0], focal=13),
            dict(id='entry', label='从门侧看工作区', eye=[9.1, 4.8, 1.55], target=[1.1, 2.0, .8], focal=20),
            dict(id='corner', label='L 形工作区总览', eye=[3.9, 4.5, 2.0], target=[1.35, 2.1, .78], focal=19),
            dict(id='fridge', label='原小冰箱与工作台 A', eye=[2.75, 2.4, 1.5], target=[1.6, .75, 1.02], focal=26),
            dict(id='board', label='原案板与工作台 B', eye=[2.35, 2.65, 1.62], target=[.87, 2.15, .81], focal=28),
            dict(id='sink', label='原独立洗手架', eye=[2.4, 5.0, 1.65], target=[.87, 3.55, .82], focal=25),
        ]
        pose(views[0])
        rep.orchestrator.set_capture_on_play(False)
        product = rep.create.render_product('/World/DesignCapture/RGB', (1280, 720))
        depth_product = rep.create.render_product('/World/DesignCapture/Depth', (512, 512))
        rgb = rep.AnnotatorRegistry.get_annotator('rgb')
        depth = rep.AnnotatorRegistry.get_annotator('distance_to_image_plane')
        rgb.attach(product)
        depth.attach(depth_product)
        for _ in range(4):
            await rep.orchestrator.step_async(delta_time=0., rt_subframes=2, pause_timeline=False)
        settings = carb.settings.get_settings()
        for key, value in [('/rtx/rendermode', 'RealTimePathTracing'), ('/rtx/post/aa/op', 3),
                           ('/rtx/post/tonemap/op', 4), ('/rtx/post/tonemap/filmIso', 200),
                           ('/rtx/post/tonemap/exposureTime', .02), ('/rtx/post/tonemap/fNumber', 5.),
                           ('/rtx/post/histogram/enabled', False)]:
            settings.set(key, value)
        samples = []
        for view in views:
            write('capture_progress.json', dict(view=view['id']))
            pose(view)
            for _ in range(24):
                await rep.orchestrator.step_async(delta_time=0., rt_subframes=2, pause_timeline=False)
                rgb.get_data()
                depth.get_data()
            color = np.asarray(rgb.get_data())[:, :, :3].copy()
            distance = np.asarray(depth.get_data()).squeeze().copy()
            assert color.shape == (720, 1280, 3) and distance.shape == (512, 512)
            assert settings.get('/rtx/rendermode') == 'RealTimePathTracing'
            Image.fromarray(color).save(OUT / (view['id'] + '.png'))
            np.save(OUT / (view['id'] + '_depth.npy'), distance)
            valid = np.isfinite(distance) & (distance > .05) & (distance < 50)
            gray = np.zeros((512, 512), dtype=np.uint8)
            gray[valid] = np.clip(distance[valid] / 10 * 255, 0, 255).astype(np.uint8)
            Image.fromarray(gray).save(OUT / (view['id'] + '_depth.png'))
            samples.append(dict(**view, world_eye_m=world(view['eye']).tolist(), world_target_m=world(view['target']).tolist(),
                rgb_mean_255=float(color.mean()), valid_depth_fraction=float(valid.mean())))
        write('capture_result.json', dict(passed=True, views=samples, light_count=17, light_exposure_ev=6,
            camera_iso=settings.get('/rtx/post/tonemap/filmIso'), f_number=settings.get('/rtx/post/tonemap/fNumber'),
            exposure_time_s=settings.get('/rtx/post/tonemap/exposureTime'), auto_exposure=settings.get('/rtx/post/histogram/enabled'),
            renderer=settings.get('/rtx/rendermode'), aa=settings.get('/rtx/post/aa/op'),
            navigation_runs=0, semantic_model_calls=0, scope='Static design review only; no robot motion or fridge-door actuation'))
    except Exception:
        write('capture_failure.json', dict(error=traceback.format_exc()))
        print(traceback.format_exc(), flush=True)


asyncio.ensure_future(capture())
while app.is_running() and not (OUT / 'capture_result.json').exists() and not (OUT / 'capture_failure.json').exists():
    app.update()
app.close(wait_for_replicator=True, exit_code=1 if (OUT / 'capture_failure.json').exists() else 0)
