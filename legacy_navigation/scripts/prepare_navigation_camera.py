"""Prepare and validate a body-mounted RGB-D camera in an existing Isaac Sim session.

Run with the localhost `isaacsim_send.py` client; call `await prepare(workspace)`
followed by `await validate(workspace)`. No robot motion or collection is claimed.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path


def write_json(path: Path, value: dict) -> None:
    """Write a readable JSON report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def read_settings(workspace: str | Path) -> tuple[Path, dict, dict, Path]:
    """Read sensor and dataset settings from the navigation workspace."""
    root = Path(workspace).resolve()
    sensors = json.loads((root / 'config/sensors.json').read_text())
    collection = json.loads((root / 'config/collection.json').read_text())
    return root, sensors, collection, Path(collection['data_root'])


def measure_scene(stage) -> dict:
    """Measure geometry and authored cameras without modifying the stage."""
    from pxr import Gf, UsdGeom, UsdPhysics

    boxes = UsdGeom.BBoxCache(0, ['default', 'render'])
    xforms = UsdGeom.XformCache()

    def bounds(path: str) -> list:
        prim = stage.GetPrimAtPath(path)
        if not prim:
            raise RuntimeError(f'Missing prim: {path}')
        box = boxes.ComputeWorldBound(prim).ComputeAlignedRange()
        return [list(box.GetMin()), list(box.GetMax())]

    camera_list = []
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Camera) and prim.GetPath().HasPrefix('/World'):
            matrix = xforms.GetLocalToWorldTransform(prim)
            camera_list.append({
                'path': str(prim.GetPath()), 'position_m': list(matrix.ExtractTranslation()),
                'forward_world': list(matrix.TransformDir(Gf.Vec3d(0, 0, -1))),
            })
    robot = stage.GetPrimAtPath('/World/L1Air/CombinedModel/SDKModel')
    return {
        'source_layer': stage.GetRootLayer().identifier,
        'meters_per_unit': UsdGeom.GetStageMetersPerUnit(stage),
        'up_axis': str(UsdGeom.GetStageUpAxis(stage)),
        'robot_bounds_m': bounds('/World/L1Air/CombinedModel'),
        'floor_bounds_m': bounds('/World/Kitchen/Kitchen_Ground'),
        'island_bounds_m': bounds('/World/Kitchen/Kitchen_InsularShelf_01'),
        'cabinet_bounds_m': bounds('/World/Kitchen/Kitchen_Cabinet002'),
        'cameras': camera_list,
        'robot_camera_count': sum('/L1Air/' in c['path'] for c in camera_list),
        'sdk_physics_variant': robot.GetVariantSet('Physics').GetVariantSelection(),
        'robot_rigid_body_count': sum(
            p.HasAPI(UsdPhysics.RigidBodyAPI) for p in stage.Traverse()
            if p.GetPath().HasPrefix('/World/L1Air')
        ),
        'composition_errors': [str(e) for e in stage.GetCompositionErrors()],
    }


async def prepare(workspace: str | Path) -> dict:
    """Copy the live scene to a new USD and add an estimated simulation camera."""
    import omni.timeline
    import omni.usd
    from isaacsim.core.experimental.objects import Camera, Cube, Cylinder
    from isaacsim.sensors.experimental.rtx import RtxCamera
    from pxr import Gf, Sdf, UsdGeom

    root, cfg, collection, data = read_settings(workspace)
    for name in collection['directories']:
        (data / name).mkdir(parents=True, exist_ok=True)
    context = omni.usd.get_context()
    stage = context.get_stage()
    output = root / cfg['scene']
    if stage.GetRootLayer().identifier not in (str(root / cfg['source_scene']), str(output)):
        raise RuntimeError('Open the configured source or RGB-D scene before preparing the camera')
    if omni.timeline.get_timeline_interface().is_playing():
        raise RuntimeError('Pause the scene before preparing the camera')
    before = measure_scene(stage)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    backup = data / 'snapshots' / stamp
    backup.mkdir(parents=True, exist_ok=False)
    stage.GetRootLayer().Export(str(backup / 'live_root.usda'))
    stage.GetSessionLayer().Export(str(backup / 'live_session.usda'))
    write_json(backup / 'scene_before.json', before)
    write_json(backup / 'streaming.json', json.loads((root / 'config/streaming.json').read_text()))
    if stage.GetRootLayer().identifier != str(output):
        if output.exists():
            raise FileExistsError(f'Refusing to replace a different RGB-D scene: {output}')
        # The copy stays beside the source, so all relative asset references stay valid.
        session = stage.GetSessionLayer().ExportToString()
        stage.GetRootLayer().Export(str(output))
        ok, error = await context.open_stage_async(str(output))
        if not ok:
            raise RuntimeError(error)
        stage = context.get_stage()
        stage.GetSessionLayer().ImportFromString(session)
    stage.SetEditTarget(stage.GetRootLayer())
    sdk = stage.GetPrimAtPath('/World/L1Air/CombinedModel/SDKModel')
    sdk.GetVariantSet('Physics').SetVariantSelection(before['sdk_physics_variant'])
    parent = stage.GetPrimAtPath(cfg['parent_prim'])
    if not parent:
        raise RuntimeError(f'Missing camera mount: {cfg["parent_prim"]}')
    cache = UsdGeom.XformCache()
    base_height = cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/World/L1Air')).ExtractTranslation()[2]
    parent_matrix = cache.GetLocalToWorldTransform(parent)
    camera_height = base_height + cfg['camera_height_above_robot_base_m']
    parent_height = parent_matrix.ExtractTranslation()[2]
    local_eye = Gf.Vec3d(cfg['camera_forward_offset_m'], 0, camera_height - parent_height)
    pitch = math.radians(cfg['pitch_down_deg'])
    forward = Gf.Vec3d(math.cos(pitch), 0, -math.sin(pitch))
    rotation = Gf.Matrix4d().SetLookAt(local_eye, local_eye + forward, Gf.Vec3d(0, 0, 1)).GetInverse()
    quat = rotation.ExtractRotationQuat()
    camera_path = cfg['parent_prim'] + '/' + cfg['camera_name']
    camera = RtxCamera(camera_path, tick_rate=cfg['sensor_rate_hz'])
    camera.set_local_poses(translations=[list(local_eye)], orientations=[[quat.GetReal(), *quat.GetImaginary()]])
    height, width = cfg['resolution_hw']
    # The experimental Camera wrapper takes optical lengths in scene units,
    # and writes tenths of scene units to the USD optical attributes.
    aperture = 0.0036
    focal = aperture / (2 * math.tan(math.radians(cfg['horizontal_fov_deg']) / 2))
    camera.camera.set_focal_lengths(focal)
    camera.camera.set_apertures(aperture, aperture * height / width)
    camera.camera.set_clipping_ranges(cfg['near_clip_m'], cfg['far_clip_m'])
    prim = stage.GetPrimAtPath(camera_path)
    prim.SetCustomDataByKey('navigation:calibrationStatus', cfg['calibration_status'])
    prim.SetCustomDataByKey('navigation:depthConvention', 'distance_to_image_plane; meters; invalid PNG=0')
    prim.CreateAttribute('navigation:resolution', Sdf.ValueTypeNames.Int2).Set(Gf.Vec2i(width, height))
    # A small, explicitly procedural housing marks the added sensor on the model.
    mount = cfg['parent_prim'] + '/NavigationCameraHousing'
    Cube(mount, sizes=1.0, colors=[[0.035, 0.04, 0.05]],
         translations=[[local_eye[0] - 0.027, 0, local_eye[2]]], scales=[[0.04, 0.09, 0.025]])
    for name, offset in [('LeftLens', -0.028), ('RightLens', 0.028)]:
        Cylinder(mount + '/' + name, radii=0.007, heights=0.004, axes='X',
                 colors=[[0.04, 0.12, 0.2]], translations=[[0.52, offset / 0.09, 0]],
                 scales=[[1 / 0.04, 1 / 0.09, 1 / 0.025]])
    stage.GetPrimAtPath(mount).SetCustomDataByKey('navigation:geometryStatus', 'Procedural sensor marker, not vendor CAD')
    # A separate viewport camera lets the user inspect the front view without moving the sensor.
    world_matrix = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    world_quat = world_matrix.ExtractRotationQuat()
    preview = Camera(cfg['preview_camera_path'])
    preview.set_world_poses(positions=[list(world_matrix.ExtractTranslation())],
                            orientations=[[world_quat.GetReal(), *world_quat.GetImaginary()]])
    preview.set_focal_lengths(focal)
    preview.set_apertures(aperture, aperture * height / width)
    preview.set_clipping_ranges(cfg['near_clip_m'], cfg['far_clip_m'])
    after = measure_scene(stage)
    counter_top = max(after['island_bounds_m'][1][2], after['cabinet_bounds_m'][1][2])
    clearance = camera_height - counter_top
    if clearance < cfg['minimum_countertop_clearance_m']:
        raise RuntimeError('Camera clearance failed; evaluate a floor-support-preserving environment adjustment')
    if after['composition_errors']:
        raise RuntimeError(str(after['composition_errors']))
    stage.GetRootLayer().Save()
    report = {
        'before': before, 'after': after, 'camera_path': camera_path,
        'camera_height_m': camera_height, 'highest_countertop_m': counter_top,
        'countertop_clearance_m': clearance, 'minimum_required_clearance_m': cfg['minimum_countertop_clearance_m'],
        'house_translation_delta_m': [0, 0, 0], 'house_adjustment_needed': False,
        'reason': 'Camera is above both main countertops; lowering the floor would remove wheel support.',
        'backup_directory': str(backup), 'data_root': str(data),
        'limitations': ['Estimated virtual camera calibration', 'Wheel drives, cmd_vel and odometry remain unconfigured'],
    }
    write_json(data / 'validation/scene_preparation.json', report)
    write_json(root / 'outputs/camera_preparation.json', report)
    print(json.dumps(report, indent=2))
    return report


async def validate(workspace: str | Path) -> dict:
    """Render registered RGB-D samples and save measured intrinsics and transforms."""
    import numpy as np
    import omni.kit.app
    import omni.replicator.core as rep
    import omni.usd
    from PIL import Image
    from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera
    from pxr import Usd, UsdGeom

    root, cfg, _, data = read_settings(workspace)
    stage = omni.usd.get_context().get_stage()
    path = cfg['parent_prim'] + '/' + cfg['camera_name']
    app = omni.kit.app.get_app()
    for _ in range(120):
        await app.next_update_async()
    # Runtime render products belong in the session layer, not the saved scene.
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        camera = RtxCamera(path, reset_xform_op_properties=False)
        sensor = CameraSensor(camera, resolution=tuple(cfg['resolution_hw']),
                              annotators=['rgb', cfg['depth_annotator']])
    original_rate = stage.GetPrimAtPath(path).GetAttribute('omni:sensor:tickRate').Get()
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        stage.GetPrimAtPath(path).GetAttribute('omni:sensor:tickRate').Set(0.0)
    render_product_path = sensor.render_product.GetPath()
    records = []
    try:
        for index in range(3):
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                await rep.orchestrator.step_async(rt_subframes=16, delta_time=0.0, pause_timeline=True)
            rgb_array, _ = sensor.get_data('rgb')
            depth_array, _ = sensor.get_data(cfg['depth_annotator'])
            if rgb_array is None or depth_array is None:
                raise RuntimeError('Camera returned no frame after rendering')
            rgb = rgb_array.numpy()[..., :3].astype(np.uint8)
            depth = depth_array.numpy().squeeze().astype(np.float32)
            minimum, maximum = cfg['valid_depth_range_m']
            valid = np.isfinite(depth) & (depth >= minimum) & (depth <= maximum)
            if tuple(rgb.shape) != (*cfg['resolution_hw'], 3) or tuple(depth.shape) != tuple(cfg['resolution_hw']):
                raise RuntimeError(f'Unexpected RGB-D shapes: {rgb.shape}, {depth.shape}')
            if float(rgb.mean()) < 30 or float(rgb.std()) < 5 or float(valid.mean()) < 0.5:
                raise RuntimeError('RGB-D frame failed image-energy, variance or depth-validity checks')
            prefix = data / 'validation' / f'front_{index:02d}'
            Image.fromarray(rgb).save(str(prefix) + '_rgb.png')
            np.save(str(prefix) + '_depth_m.npy', depth)
            depth_mm = np.zeros(depth.shape, dtype=np.uint16)
            depth_mm[valid] = np.rint(depth[valid] / cfg['depth_png_unit_m']).astype(np.uint16)
            Image.fromarray(depth_mm).save(str(prefix) + '_depth_mm.png')
            # This color view is only for inspection; metric depth is saved separately.
            preview = np.where(valid, np.clip((maximum - depth) / maximum, 0, 1) * 255, 0).astype(np.uint8)
            Image.fromarray(preview).save(str(prefix) + '_depth_preview.png')
            records.append({'index': index, 'rgb_mean': float(rgb.mean()), 'rgb_std': float(rgb.std()),
                            'valid_depth_fraction': float(valid.mean()),
                            'valid_depth_min_m': float(depth[valid].min()),
                            'valid_depth_max_m': float(depth[valid].max()), 'prefix': str(prefix)})
    finally:
        # This API currently exposes cleanup through its destructor only.
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            sensor.__del__()
            stage.GetPrimAtPath(path).GetAttribute('omni:sensor:tickRate').Set(original_rate)
        # The current runtime can leave a product target on the global settings
        # after destroying the texture. Remove that target from both authored layers.
        settings = stage.GetPrimAtPath('/Render/OmniverseGlobalRenderSettings')
        if settings:
            for layer in (stage.GetRootLayer(), stage.GetSessionLayer()):
                with Usd.EditContext(stage, layer):
                    settings.GetRelationship('products').RemoveTarget(render_product_path)
    usd_camera = UsdGeom.Camera(stage.GetPrimAtPath(path))
    focal = usd_camera.GetFocalLengthAttr().Get()
    horizontal = usd_camera.GetHorizontalApertureAttr().Get()
    vertical = usd_camera.GetVerticalApertureAttr().Get()
    height, width = cfg['resolution_hw']
    world_from_camera = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(path))
    world_from_base = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath('/World/L1Air'))
    base_from_camera = world_from_camera * world_from_base.GetInverse()
    calibration = {
        'camera_path': path, 'resolution_hw': [height, width],
        'K': [[width * focal / horizontal, 0, width / 2], [0, height * focal / vertical, height / 2], [0, 0, 1]],
        'horizontal_fov_deg': math.degrees(2 * math.atan(horizontal / (2 * focal))),
        'vertical_fov_deg': math.degrees(2 * math.atan(vertical / (2 * focal))),
        'usd_focal_length_tenths_scene_unit': focal,
        'usd_aperture_tenths_scene_unit': [horizontal, vertical],
        'world_from_camera_usd_row_vector': [list(row) for row in world_from_camera],
        'base_from_camera_usd_row_vector': [list(row) for row in base_from_camera],
        'camera_axes_usd': '+X right, +Y up, -Z forward',
        'optical_axes': '+X right, +Y down, +Z forward; optical-to-USD=diag(1,-1,-1)',
        'depth_type': 'optical-axis Z, distance_to_image_plane',
        'depth_unit': 'meter for NPY; millimeter for PNG; PNG invalid=0',
        'valid_depth_range_m': cfg['valid_depth_range_m'], 'status': cfg['calibration_status'],
        'ground_first_visible_forward_distance_m': cfg['camera_height_above_robot_base_m'] / math.tan(
            math.radians(cfg['pitch_down_deg']) + math.atan(vertical / (2 * focal))),
    }
    write_json(data / 'calibration/front_rgbd.json', calibration)
    report = {'pass': True, 'camera_path': path, 'frames': records,
              'mode': 'Three static rendering checks, not navigation trajectories or synchronization validation',
              'calibration': str(data / 'calibration/front_rgbd.json')}
    write_json(data / 'validation/rgbd_validation.json', report)
    write_json(root / 'outputs/rgbd_validation.json', report)
    stage.GetRootLayer().Save()
    print(json.dumps(report, indent=2))
    return report
