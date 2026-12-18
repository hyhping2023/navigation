"""Inspect the assembled L1 in the existing Isaac Sim process."""
from pathlib import Path
import json


async def open_and_validate(workspace, physics_seconds=3.0):
    import carb
    import omni.kit.app
    import omni.physx
    import omni.timeline
    import omni.usd
    from pxr import Gf, UsdGeom, UsdLux, UsdPhysics
    from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file

    workspace = Path(workspace).resolve()
    report_folder = workspace / 'outputs'
    scene_path = workspace / 'scenes/kitchen_l1_combined.usda'
    app = omni.kit.app.get_app()
    timeline = omni.timeline.get_timeline_interface()
    context = omni.usd.get_context()
    timeline.stop()
    await context.close_stage_async()
    ok, error = await context.open_stage_async(str(scene_path))
    if not ok:
        raise RuntimeError(error)
    for _ in range(180):
        await app.next_update_async()
    stage = context.get_stage()
    root_path = '/World/L1Air/CombinedModel'
    model = stage.GetPrimAtPath(root_path)
    assert model.IsValid()
    assert not stage.GetPrimAtPath('/World/L1Air/SDKModel').IsActive()
    assert stage.GetPrimAtPath(root_path + '/Chassis/Visual').IsValid()
    assert stage.GetPrimAtPath(root_path + '/SDKModel/Geometry/xarm_body_link0').IsValid()
    assert not stage.GetCompositionErrors(), stage.GetCompositionErrors()
    for name, schema, minimum in (
        ('NavigationDome', UsdLux.DomeLight, 100),
        ('NavigationKey', UsdLux.DistantLight, 500),
    ):
        assert schema(stage.GetPrimAtPath('/World/' + name)).GetIntensityAttr().Get() >= minimum
    get_active_viewport().camera_path = '/World/Cameras/Robot'
    import runpy
    runpy.run_path(str(workspace / 'scripts/streaming_bootstrap.py'))['apply_rendering_profile']()

    bbox_cache = UsdGeom.BBoxCache(0, ['default', 'render'])
    model_box = bbox_cache.ComputeWorldBound(model).ComputeAlignedRange()
    assert abs(model_box.GetMin()[2]) < 1e-5, model_box
    assert model_box.GetMax()[2] > 1.0, model_box
    world_transform = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath('/World/L1Air'))
    timeline.set_time_codes_per_second(60)
    timeline.set_end_time(60)
    timeline.play()
    start = timeline.get_current_time()
    for _ in range(1000):
        await app.next_update_async()
        if timeline.get_current_time() - start >= physics_seconds:
            break
    elapsed = timeline.get_current_time() - start
    assert elapsed >= physics_seconds, elapsed
    timeline.pause()

    query = omni.physx.get_physx_scene_query_interface()
    floor_hit = query.raycast_closest((-0.9, -0.6, 2.0), (0, 0, -1), 3.0)
    floor_path = str(floor_hit.get('collision', ''))
    assert floor_hit.get('hit') and '/Kitchen_Ground' in floor_path, floor_hit
    assert abs(floor_hit['position'][2]) < 0.02, floor_hit

    assembly = json.loads((workspace / 'generated/l1_air/combined/assembly_report.json').read_text())
    lo, hi = assembly['chassis_bounds_m']
    center = Gf.Vec3d(*[(a + b) * 0.5 for a, b in zip(lo, hi)])
    world_center = world_transform.Transform(center)
    half = [(b - a) * 0.5 for a, b in zip(lo, hi)]
    half[2] -= 0.002  # Avoid the deliberate wheel/floor contact at z=0.
    orientation = world_transform.ExtractRotationQuat()
    obstacle_paths = set()

    def on_overlap(hit):
        path = str(hit.collision)
        if path.startswith('/World/Kitchen/') and '/Kitchen_Ground' not in path:
            obstacle_paths.add(path)
        return True

    query.overlap_box(carb.Float3(*half), carb.Float3(*world_center),
        carb.Float4(*orientation.GetImaginary(), orientation.GetReal()), on_overlap, False)
    assert not obstacle_paths, f'Chassis overlaps kitchen: {sorted(obstacle_paths)}'

    for _ in range(120):
        await app.next_update_async()
    png = report_folder / 'kitchen_l1_combined.png'
    request = capture_viewport_to_file(get_active_viewport(), str(png))
    await request.wait_for_result()
    for _ in range(120):
        if png.is_file():
            break
        await app.next_update_async()
    assert png.is_file()
    report = {
        'scene': str(scene_path), 'load_success': True, 'physics_seconds': elapsed,
        'composition_errors': [str(x) for x in stage.GetCompositionErrors()],
        'combined_world_bounds_m': [list(model_box.GetMin()), list(model_box.GetMax())],
        'floor_hit': {k: str(v) for k, v in floor_hit.items()},
        'chassis_kitchen_obstacle_overlaps': sorted(obstacle_paths),
        'old_sdk_model_inactive': not stage.GetPrimAtPath('/World/L1Air/SDKModel').IsActive(),
        'collider_count': sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in stage.Traverse()),
        'preview': str(png), 'mode': 'static assembled geometry; wheel dynamics not configured',
        'mount_height_m': assembly['sdk_mount_height_m'],
        'adapter_height_m': assembly['procedural_adapter_height_m'],
    }
    (report_folder / 'combined_validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    return report
