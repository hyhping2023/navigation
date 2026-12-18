"""Short session-only lighting ablations. Never write input scenes or benchmark records."""
import asyncio
import json
import os
from pathlib import Path
import time
import traceback

OUT = Path(os.environ['CLASSROOM_LIGHT_OUTPUT'])
JOB = json.loads((OUT / 'job.json').read_text())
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


async def diagnose():
    try:
        import carb
        import numpy as np
        import omni.kit.app
        import omni.replicator.core as rep
        import omni.timeline
        import omni.usd
        from PIL import Image
        from pxr import Gf, Usd, UsdGeom, UsdLux, UsdShade

        timeline = omni.timeline.get_timeline_interface()
        timeline.stop()
        timeline.set_auto_update(False)
        ok, error = await omni.usd.get_context().open_stage_async(JOB['scene'])
        if not ok:
            raise RuntimeError(str(error))
        stage = omni.usd.get_context().get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        lights = [p for p in stage.Traverse() if p.HasAPI(UsdLux.LightAPI)]
        diffusers = [p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh) and '/Lights___opal_diffuser/' in str(p.GetPath())]
        assert len(lights) == 17 and len(diffusers) == 1
        # Geometric first-hit test for each emitter's central downward ray, both triangle sides.
        triangles, owners = [], []
        for prim in stage.Traverse():
            if not prim.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(prim)
            points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
            matrix = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
            world = points @ matrix[:3, :3] + matrix[3, :3]
            indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
            cursor = 0
            for count in mesh.GetFaceVertexCountsAttr().Get():
                polygon = indices[cursor:cursor + count]
                cursor += count
                for j in range(1, count - 1):
                    triangles.append(world[[polygon[0], polygon[j], polygon[j + 1]]])
                    owners.append(str(prim.GetPath()))
        triangles = np.asarray(triangles)
        edge1 = triangles[:, 1] - triangles[:, 0]
        edge2 = triangles[:, 2] - triangles[:, 0]
        rays = []
        for light in lights:
            matrix = np.asarray(UsdGeom.Xformable(light).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
            origin = matrix[3, :3]
            direction = -matrix[2, :3] / np.linalg.norm(matrix[2, :3])
            h = np.cross(direction, edge2)
            det = np.einsum('ij,ij->i', edge1, h)
            inverse = np.zeros_like(det)
            np.divide(1., det, out=inverse, where=np.abs(det) > 1e-10)
            displacement = origin - triangles[:, 0]
            u = inverse * np.einsum('ij,ij->i', displacement, h)
            q = np.cross(displacement, edge1)
            v = inverse * (q @ direction)
            distance = inverse * np.einsum('ij,ij->i', edge2, q)
            valid = (np.abs(det) > 1e-10) & (u >= 0) & (v >= 0) & (u + v <= 1) & (distance > 1e-5)
            first = int(np.argmin(np.where(valid, distance, np.inf)))
            rays.append(dict(light=str(light.GetPath()), origin_m=origin.tolist(), direction=direction.tolist(),
                first_mesh=owners[first] if valid.any() else None,
                first_distance_mm=float(distance[first] * 1000) if valid.any() else None))
        materials = []
        for prim in diffusers:
            material, relationship = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
            shaders = []
            if material:
                for node in Usd.PrimRange(material.GetPrim()):
                    if node.IsA(UsdShade.Shader):
                        shader = UsdShade.Shader(node)
                        shaders.append(dict(path=str(node.GetPath()), id=str(shader.GetIdAttr().Get()),
                            inputs={i.GetBaseName(): str(i.Get()) for i in shader.GetInputs()}))
            materials.append(dict(mesh=str(prim.GetPath()), material=str(material.GetPath()) if material else None,
                shaders=shaders))
        write('geometry_audit.json', dict(emitter_central_rays=rays, diffuser_materials=materials))
        transforms = []
        for name, aspect, focal in [('RGB', 16 / 9, 24.), ('Depth', 1., 18.)]:
            camera = UsdGeom.Camera.Define(stage, '/World/LightDiagnostic/' + name)
            camera.CreateHorizontalApertureAttr(36.)
            camera.CreateVerticalApertureAttr(36. / aspect)
            camera.CreateFocalLengthAttr(focal)
            camera.CreateClippingRangeAttr(Gf.Vec2f(.05, 50.))
            transforms.append(camera.AddTransformOp())
        def pose(view):
            p = JOB['poses'][view]
            matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*p['eye']), Gf.Vec3d(*p['target']), Gf.Vec3d(0, 0, 1)).GetInverse()
            for transform in transforms:
                transform.Set(matrix)
        pose(0)
        rep.orchestrator.set_capture_on_play(False)
        product = rep.create.render_product('/World/LightDiagnostic/RGB', (1280, 720))
        depth_product = rep.create.render_product('/World/LightDiagnostic/Depth', (512, 512))
        rgb = rep.AnnotatorRegistry.get_annotator('rgb')
        depth = rep.AnnotatorRegistry.get_annotator('distance_to_image_plane')
        rgb.attach(product)
        depth.attach(depth_product)
        for _ in range(4):
            await rep.orchestrator.step_async(delta_time=0., rt_subframes=2, pause_timeline=False)
        settings = carb.settings.get_settings()
        for key, value in [('/rtx/rendermode', 'RealTimePathTracing'), ('/rtx/post/aa/op', 3),
                           ('/rtx/post/tonemap/op', 4), ('/rtx/post/tonemap/filmIso', 200)]:
            settings.set(key, value)
        keys = ['op', 'filmIso', 'exposureTime', 'fNumber', 'responsivity', 'enableSrgbToGamma', 'whitepoint',
                'cm2Factor', 'colorMode']
        before = {key: settings.get('/rtx/post/tonemap/' + key) for key in keys}
        before['auto_exposure_enabled'] = settings.get('/rtx/post/histogram/enabled')
        ops = [UsdGeom.Xformable(p).AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, 'diagnosticOffset') for p in lights]
        results = []
        for condition in ['baseline', 'emitters_down_30mm', 'hide_diffuser', 'light_EV6', 'camera_ISO800', 'baseline_repeat']:
            write('progress.json', dict(condition=condition))
            for light, op in zip(lights, ops):
                op.Set(Gf.Vec3d(0, 0, -.03 if condition == 'emitters_down_30mm' else 0))
                light.GetAttribute('inputs:exposure').Set(6. if condition == 'light_EV6' else 4.)
            for prim in diffusers:
                UsdGeom.Imageable(prim).CreateVisibilityAttr().Set('invisible' if condition == 'hide_diffuser' else 'inherited')
            settings.set('/rtx/post/tonemap/filmIso', 800 if condition == 'camera_ISO800' else 200)
            rows = []
            for view in range(4):
                pose(view)
                for _ in range(16):
                    await rep.orchestrator.step_async(delta_time=0., rt_subframes=1, pause_timeline=False)
                    rgb.get_data()
                    depth.get_data()
                color = np.asarray(rgb.get_data())[:, :, :3].copy()
                distance = np.asarray(depth.get_data()).squeeze().copy()
                assert color.shape == (720, 1280, 3) and distance.shape == (512, 512)
                Image.fromarray(color).save(OUT / f'{condition}_view_{view}.png')
                np.save(OUT / f'{condition}_view_{view}_depth.npy', distance)
                y = color.astype(float) @ np.array([.2126, .7152, .0722])
                # Exclude the upper half with bright fixtures; evaluate the lower wall and floor.
                roi = y[360:, 128:1152]
                rows.append(dict(view=view, mean_luma_255=float(y.mean()),
                    lower_wall_floor_mean_255=float(roi.mean()), lower_wall_floor_median_255=float(np.median(roi)),
                    full_saturated_pixel_fraction=float((color >= 250).all(axis=2).mean())))
            results.append(dict(condition=condition, views=rows,
                actual_iso=settings.get('/rtx/post/tonemap/filmIso'), actual_tonemapper=settings.get('/rtx/post/tonemap/op'),
                renderer=settings.get('/rtx/rendermode'), aa=settings.get('/rtx/post/aa/op')))
        write('result.json', dict(passed=True, initial_effective_tonemap_settings=before, results=results,
            lights=17, inputs_modified=False, navigation_runs=0, model_calls=0,
            scope='One process, four static views; brightness/occlusion diagnosis only, no performance or navigation scoring'))
    except Exception:
        write('failure.json', dict(error=traceback.format_exc()))
        print(traceback.format_exc(), flush=True)


asyncio.ensure_future(diagnose())
while app.is_running() and not (OUT / 'result.json').exists() and not (OUT / 'failure.json').exists():
    app.update()
app.close(wait_for_replicator=True, exit_code=1 if (OUT / 'failure.json').exists() else 0)
