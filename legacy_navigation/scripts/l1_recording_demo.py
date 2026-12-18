"""Physical differential-drive recording demo for the L1 kitchen scene.

Wheel geometry comes from CAD measurements. Mass, inertia, friction, drive gains
and low-friction support spheres are provisional simulation parameters.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path


CAPTURE_QUALITY = {
    'rgb_render_scale': 4,
    'rgb_antialiasing': 'none',
    'overview_antialiasing': 'dlss',
    'dlss_mode': 'quality',
    'samples_per_pixel': 4,
    'rt_subframes': 8,
    'rgb_downsample': 'box',
    'rgb_reconstruction_sigma_px': 0.6,
}

def write_json(path: Path, value: dict) -> None:
    """Persist JSON with readable formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


async def build_demo(workspace: str | Path) -> dict:
    """Build a separate mobile scene without changing the prepared source scene."""
    import omni.kit.app
    import omni.timeline
    import omni.usd
    from isaacsim.core.experimental.materials import RigidBodyMaterial
    from isaacsim.core.experimental.objects import Camera, Cube, Cylinder, Sphere
    from isaacsim.core.experimental.prims import GeomPrim, RigidPrim, XformPrim
    from isaacsim.core.experimental.utils import stage as stage_utils
    from isaacsim.core.simulation_manager import SimulationManager
    from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics

    root = Path(workspace).resolve()
    data = Path(json.loads((root / 'config/collection.json').read_text())['data_root'])
    context = omni.usd.get_context()
    timeline = omni.timeline.get_timeline_interface()
    timeline.stop()
    await omni.kit.app.get_app().next_update_async()
    source = root / 'scenes/kitchen_l1_rgbd.usda'
    target = root / 'scenes/kitchen_l1_recording_demo.usda'
    if context.get_stage().GetRootLayer().identifier != str(source):
        ok, error = await context.open_stage_async(str(source))
        if not ok:
            raise RuntimeError(error)
    stage = context.get_stage()
    snapshot = data / 'snapshots' / ('before_demo_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    snapshot.mkdir(parents=True, exist_ok=False)
    stage.GetRootLayer().Export(str(snapshot / 'root.usda'))
    stage.GetSessionLayer().Export(str(snapshot / 'session.usda'))
    stage.GetRootLayer().Export(str(target))
    ok, error = await context.open_stage_async(str(target))
    if not ok:
        raise RuntimeError(error)
    stage = context.get_stage()
    stage.SetEditTarget(stage.GetRootLayer())
    robot_root = '/World/L1Air/DemoPhysics'
    base_path = robot_root + '/Base'
    visual = base_path + '/Visual'
    stage_utils.define_prim(base_path, type_name='Xform')
    XformPrim(base_path)
    # Namespace copy preserves the live assembly overrides and its sensor mount.
    Sdf.CopySpec(stage.GetRootLayer(), '/World/L1Air/CombinedModel', stage.GetRootLayer(), visual)
    stage.RemovePrim('/World/L1Air/CombinedModel')
    stage.GetPrimAtPath(visual + '/SDKModel').GetVariantSet('Physics').SetVariantSelection('none')
    for prim in list(Usd.PrimRange(stage.GetPrimAtPath(visual))):
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr().Set(False)
        if prim.IsA(UsdPhysics.Joint):
            prim.SetActive(False)
    measurements = json.loads((root / 'generated/l1_air/combined/assembly_report.json').read_text())
    wheels = sorted(measurements['wheel_geometry_measurements'], key=lambda item: -item['center_m'][1])
    radius = sum(item['radius_from_bounds_m'] for item in wheels) / 2
    track = wheels[0]['center_m'][1] - wheels[1]['center_m'][1]
    tire = RigidBodyMaterial('/World/DemoMaterials/Tire', static_frictions=0.9,
                              dynamic_frictions=0.8, restitutions=0.0)
    support = RigidBodyMaterial('/World/DemoMaterials/Support', static_frictions=0.01,
                                 dynamic_frictions=0.01, restitutions=0.0)
    PhysxSchema.PhysxMaterialAPI(stage.GetPrimAtPath('/World/DemoMaterials/Support')).CreateFrictionCombineModeAttr().Set('min')
    PhysxSchema.PhysxMaterialAPI(stage.GetPrimAtPath('/World/DemoMaterials/Tire')).CreateFrictionCombineModeAttr().Set('max')

    def add_collider(path: str) -> None:
        GeomPrim(path, apply_collision_apis=True)
        UsdGeom.Imageable(stage.GetPrimAtPath(path)).CreateVisibilityAttr().Set('invisible')
        collision = PhysxSchema.PhysxCollisionAPI.Apply(stage.GetPrimAtPath(path))
        collision.CreateContactOffsetAttr().Set(0.002)
        collision.CreateRestOffsetAttr().Set(0.0)

    Cube(base_path + '/BaseCollider', sizes=1, translations=[[-0.0105, 0, 0.15]],
         scales=[[0.576, 0.456, 0.18]])
    add_collider(base_path + '/BaseCollider')
    Cube(base_path + '/UpperCollider', sizes=1, translations=[[-0.03, 0, 0.65]],
         scales=[[0.25, 0.475, 0.77]])
    add_collider(base_path + '/UpperCollider')
    body = RigidPrim(base_path, masses=35.0)
    mass = UsdPhysics.MassAPI(stage.GetPrimAtPath(base_path))
    mass.CreateCenterOfMassAttr().Set(Gf.Vec3f(0, 0, 0.35))
    mass.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(3.8, 4.1, 1.5))
    for name, x in [('FrontSupport', 0.21), ('RearSupport', -0.23)]:
        path = base_path + '/' + name
        Sphere(path, radii=0.03, translations=[[x, 0, 0.03]])
        add_collider(path)
        GeomPrim(path).apply_physics_materials(support)
    # Joint schema authoring has no equivalent experimental object wrapper.
    for name, geometry in zip(('Left', 'Right'), wheels):
        path = robot_root + '/' + name + 'Wheel'
        center = geometry['center_m']
        Cylinder(path, radii=radius, heights=0.03, axes='Y', translations=[center])
        add_collider(path)
        RigidPrim(path, masses=1.0)
        GeomPrim(path).apply_physics_materials(tire)
        wheel_mass = UsdPhysics.MassAPI(stage.GetPrimAtPath(path))
        wheel_mass.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(0.0012, 0.0021, 0.0012))
        joint = UsdPhysics.RevoluteJoint.Define(stage, robot_root + '/' + name + 'WheelJoint')
        joint.CreateBody0Rel().SetTargets([base_path])
        joint.CreateBody1Rel().SetTargets([path])
        joint.CreateAxisAttr().Set('Y')
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*center))
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0))
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), 'angular')
        drive.CreateTypeAttr().Set('force')
        drive.CreateStiffnessAttr().Set(0.0)
        drive.CreateDampingAttr().Set(25.0)
        drive.CreateMaxForceAttr().Set(6.0)
        drive.CreateTargetVelocityAttr().Set(0.0)
    articulation = stage.GetPrimAtPath(robot_root)
    UsdPhysics.ArticulationRootAPI.Apply(articulation)
    api = PhysxSchema.PhysxArticulationAPI.Apply(articulation)
    api.CreateEnabledSelfCollisionsAttr().Set(False)
    api.CreateSolverPositionIterationCountAttr().Set(32)
    api.CreateSolverVelocityIterationCountAttr().Set(8)
    SimulationManager.switch_physics_engine('physx')
    SimulationManager.setup_simulation(dt=1 / 120, device='cpu')
    scene = PhysxSchema.PhysxSceneAPI(stage.GetPrimAtPath('/World/PhysicsScene'))
    scene.CreateSolverTypeAttr().Set('TGS')
    # The fixed overview captures the real robot motion; it never drives the robot.
    view = Camera('/World/Cameras/RecordingDemo')
    matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(-0.2, -1.55, 1.8),
                                    Gf.Vec3d(-0.2, -0.78, 0.45), Gf.Vec3d(0, 0, 1)).GetInverse()
    quat = matrix.ExtractRotationQuat()
    view.set_world_poses(positions=[list(matrix.ExtractTranslation())],
                         orientations=[[quat.GetReal(), *quat.GetImaginary()]])
    view.set_focal_lengths(1.0)
    view.set_apertures(2.0955, 2.0955 * 9 / 16)
    view.set_clipping_ranges(0.02, 100)
    sensor_path = visual + '/SDKModel/Geometry/xarm_body_link0/NavigationRGBD'
    stage.GetPrimAtPath(sensor_path).GetAttribute('omni:sensor:tickRate').Set(0.0)
    config = {
        'scene': str(target), 'robot_root': robot_root, 'base_path': base_path,
        'camera_path': sensor_path, 'overview_camera': '/World/Cameras/RecordingDemo',
        'wheel_radius_m': radius, 'wheel_track_m': track, 'wheel_measurements': wheels,
        'physics_hz': 120, 'control_hz': 30, 'observation_hz': 10,
        'capture_quality': dict(CAPTURE_QUALITY),
        'base_mass_kg_estimate': 35, 'wheel_mass_kg_estimate': 1,
        'mode': 'Physical wheel-joint drive with an uncalibrated simplified chassis; frozen arm posture',
        'limitations': ['Mass, inertia, friction and gains are estimates',
                       'Support wheels are approximated by low-friction spheres',
                       'CAD wheel visual shells remain part of the body; separate wheel collision bodies provide traction',
                       'One short static-kitchen task; no general navigation success claim'],
    }
    stage.GetRootLayer().Save()
    write_json(root / 'config/recording_demo.json', config)
    write_json(data / 'validation/demo_physics_setup.json', config)
    print(json.dumps(config, indent=2))
    return config


async def test_drive(workspace: str | Path) -> dict:
    """Check actual base displacement and heading response under wheel control."""
    import numpy as np
    import omni.kit.app
    import omni.timeline
    from isaacsim.core.experimental.prims import Articulation
    from isaacsim.core.simulation_manager import SimulationManager

    root = Path(workspace)
    config = json.loads((root / 'config/recording_demo.json').read_text())
    timeline = omni.timeline.get_timeline_interface()
    timeline.set_auto_update(False)
    robot = Articulation(config['robot_root'])
    timeline.play()
    timeline.commit()
    await omni.kit.app.get_app().next_update_async()
    SimulationManager.initialize_physics()
    for _ in range(120):
        SimulationManager.step()
    indices = robot.get_dof_indices(['LeftWheelJoint', 'RightWheelJoint'])

    def pose() -> list:
        position, quat = robot.get_world_poses()
        q = quat.numpy()[0]
        yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        return [*position.numpy()[0].tolist(), yaw]

    start = pose()
    for _ in range(120):
        robot.set_dof_velocity_targets([[0.1 / config['wheel_radius_m']] * 2], dof_indices=indices)
        SimulationManager.step()
    straight = pose()
    rates = np.array([[-0.4 * config['wheel_track_m'] / 2, 0.4 * config['wheel_track_m'] / 2]]) / config['wheel_radius_m']
    for _ in range(120):
        robot.set_dof_velocity_targets(rates, dof_indices=indices)
        SimulationManager.step()
    turn = pose()
    robot.set_dof_velocity_targets([[0.0, 0.0]], dof_indices=indices)
    for _ in range(60):
        SimulationManager.step()
    timeline.pause()
    timeline.commit()
    report = {'start': start, 'after_straight': straight, 'after_turn': turn,
              'translation_m': float(np.linalg.norm(np.array(straight[:2]) - start[:2])),
              'heading_change_rad': math.atan2(math.sin(turn[3] - straight[3]), math.cos(turn[3] - straight[3])),
              'joint_names': robot.dof_names, 'final_joint_velocities': robot.get_dof_velocities().numpy().tolist()}
    print(json.dumps(report, indent=2))
    write_json(root / 'outputs/demo_drive_test.json', report)
    return report


async def record_demo(workspace: str | Path) -> dict:
    """Drive one feedback-controlled task and record real physics and sensor frames."""
    import runpy
    import time
    import traceback

    import carb
    import numpy as np
    import omni.kit.app
    import omni.physx
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from PIL import Image
    from isaacsim.core.experimental.objects import Camera
    from isaacsim.core.experimental.prims import Articulation
    from isaacsim.core.simulation_manager import SimulationManager
    from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera
    from omni.kit.viewport.utility import get_active_viewport
    from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Sdf, Usd, UsdGeom

    root = Path(workspace).resolve()
    cfg = json.loads((root / 'config/recording_demo.json').read_text())
    data = Path(json.loads((root / 'config/collection.json').read_text())['data_root'])
    capture_cfg = {**CAPTURE_QUALITY, **cfg.get('capture_quality', {})}
    reconstruct_rgb = runpy.run_path(str(root / 'scripts/rgb_capture_quality.py'))['reconstruct_rgb']
    episode_id = 'demo_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = data / 'episodes' / ('.partial_' + episode_id)
    for name in ['rgb', 'depth_mm', 'third_person']:
        (output / name).mkdir(parents=True, exist_ok=False)
    progress_path = data / 'validation/demo_recording_progress.json'
    write_json(progress_path, {'status': 'loading', 'episode_id': episode_id, 'directory': str(output)})
    timeline = omni.timeline.get_timeline_interface()
    context = omni.usd.get_context()
    app = omni.kit.app.get_app()
    timeline.stop()
    timeline.commit()
    await context.close_stage_async()
    Sdf.Layer.FindOrOpen(cfg['scene']).Reload()
    ok, error = await context.open_stage_async(cfg['scene'])
    if not ok:
        raise RuntimeError(error)
    stage = context.get_stage()
    stage.SetEditTarget(stage.GetRootLayer())
    view = Camera(cfg['overview_camera'])
    matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(-0.2, -1.55, 1.8),
                                    Gf.Vec3d(-0.2, -0.78, 0.45), Gf.Vec3d(0, 0, 1)).GetInverse()
    quat = matrix.ExtractRotationQuat()
    view.set_world_poses(positions=[list(matrix.ExtractTranslation())],
                         orientations=[[quat.GetReal(), *quat.GetImaginary()]])
    view.set_focal_lengths(1.0)
    view.set_apertures(2.0955, 2.0955 * 9 / 16)
    get_active_viewport().camera_path = cfg['overview_camera']
    for path in [cfg['base_path'], cfg['robot_root'] + '/LeftWheel', cfg['robot_root'] + '/RightWheel']:
        PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(path)).CreateThresholdAttr().Set(0.0)
    stage.GetRootLayer().Save()
    SimulationManager.setup_simulation(dt=1 / cfg['physics_hz'], device='cpu')
    SimulationManager.enable_fabric(True)
    rep.orchestrator.set_capture_on_play(False)
    for _ in range(100):
        await app.next_update_async()
    robot = Articulation(cfg['robot_root'])
    timeline.set_auto_update(False)
    timeline.play()
    timeline.commit()
    await app.next_update_async()
    SimulationManager.initialize_physics()
    indices = robot.get_dof_indices(['LeftWheelJoint', 'RightWheelJoint'])
    robot.set_dof_velocity_targets([[0, 0]], dof_indices=indices)
    for _ in range(120):
        SimulationManager.step(update_fabric=True)
    contact_count = 0
    contacts = []

    def on_contacts(headers, contact_data) -> None:
        nonlocal contact_count
        contact_count += len(headers)
        for header in headers:
            paths = [str(PhysicsSchemaTools.intToSdfPath(header.actor0)),
                     str(PhysicsSchemaTools.intToSdfPath(header.actor1))]
            if any(path.startswith('/World/L1Air') for path in paths):
                obstacle = [path for path in paths if path.startswith('/World/Kitchen') and 'Ground' not in path]
                if obstacle:
                    contacts.append({'paths': paths, 'sim_time_s': SimulationManager.get_simulation_time()})

    subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(on_contacts)
    scene_query = omni.physx.get_physx_scene_query_interface()
    sensors = []
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        front = CameraSensor(RtxCamera(cfg['camera_path'], reset_xform_op_properties=False),
                             resolution=(480 * capture_cfg['rgb_render_scale'], 640 * capture_cfg['rgb_render_scale']),
                             annotators=['rgb'])
        sensors.append(front)
        # Depth keeps the original pixel grid and metric values; RGB alone is supersampled.
        front_depth = CameraSensor(RtxCamera(cfg['camera_path'], reset_xform_op_properties=False),
                                   resolution=(480, 640), annotators=['distance_to_image_plane'])
        sensors.append(front_depth)
        overview = CameraSensor(RtxCamera(cfg['overview_camera'], tick_rate=0, reset_xform_op_properties=False),
                                resolution=(720, 1280), annotators=['rgb'])
        sensors.append(overview)
        for sensor, antialiasing in zip(sensors, [capture_cfg['rgb_antialiasing'], 'none',
                                                 capture_cfg['overview_antialiasing']]):
            product = sensor.render_product.GetPrim()
            product.ApplyAPI('OmniRtxPostDebugSettingsAPI_1')
            product.ApplyAPI('OmniRtxSettingsRtAdvancedAPI_1')
            product.GetAttribute('omni:rtx:post:aa:op').Set(antialiasing)
            product.GetAttribute('omni:rtx:post:dlss:execMode').Set(capture_cfg['dlss_mode'])
            product.GetAttribute('omni:rtx:rtpt:spp').Set(capture_cfg['samples_per_pixel'])
    for _ in range(2):
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            await rep.orchestrator.step_async(delta_time=0.0, rt_subframes=capture_cfg['rt_subframes'], pause_timeline=False)
    goal = np.array([0.5, -0.95])
    target_yaw = math.pi / 2
    commands = []
    states = []
    frame_records = []
    events = []
    previous_command = np.zeros(2)
    stable_time = 0.0
    outcome = 'timeout'
    physics_start = SimulationManager.get_simulation_time()
    start_position = robot.get_world_poses()[0].numpy()[0].copy()
    initial_camera_world = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(cfg['camera_path']))
    initial_base_world = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(cfg['base_path']))
    camera_from_base = initial_camera_world * initial_base_world.GetInverse()
    collision_paths = set()
    last_phase = None

    def read_state() -> tuple:
        positions, orientations = robot.get_world_poses()
        position = positions.numpy()[0].copy()
        q = orientations.numpy()[0].copy()
        yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        linear, angular = robot.get_velocities()
        velocities = np.concatenate((linear.numpy()[0], angular.numpy()[0]))
        return position, q, yaw, velocities

    def check_overlap(position, q) -> None:
        matrix = Gf.Matrix4d().SetRotate(Gf.Quatd(float(q[0]), Gf.Vec3d(*map(float, q[1:]))))
        matrix.SetRow(3, Gf.Vec4d(*map(float, position), 1))

        def on_hit(hit) -> bool:
            path = str(hit.collision)
            if path.startswith('/World/Kitchen/') and 'Ground' not in path:
                collision_paths.add(path)
            return True

        for center, half in [((-0.0105, 0, 0.15), (0.288, 0.228, 0.09)),
                             ((-0.03, 0, 0.65), (0.125, 0.2375, 0.385))]:
            location = matrix.Transform(Gf.Vec3d(*center))
            scene_query.overlap_box(carb.Float3(*half), carb.Float3(*location),
                                    carb.Float4(float(q[1]), float(q[2]), float(q[3]), float(q[0])),
                                    on_hit, False)

    capture_wall_start = time.perf_counter()
    try:
        for step in range(cfg['physics_hz'] * 40 + 1):
            t = step / cfg['physics_hz']
            position, q, yaw, velocity = read_state()
            distance = float(np.linalg.norm(goal - position[:2]))
            yaw_error = math.atan2(math.sin(target_yaw - yaw), math.cos(target_yaw - yaw))
            if step % 4 == 0:
                check_overlap(position, q)
                if collision_paths or contacts:
                    outcome = 'collision'
                    break
                if not np.all(np.isfinite(position)) or abs(float(position[2])) > 0.05:
                    raise RuntimeError(f'Unstable robot pose: {position}')
                if t < 0.5:
                    phase, desired = 'initial_stop', np.zeros(2)
                elif distance > 0.035:
                    heading = math.atan2(goal[1] - position[1], goal[0] - position[0])
                    error = math.atan2(math.sin(heading - yaw), math.cos(heading - yaw))
                    if abs(error) > 0.12:
                        phase, desired = 'align_path', np.array([0.0, np.clip(1.8 * error, -0.6, 0.6)])
                    else:
                        phase = 'drive_to_island'
                        desired = np.array([min(0.18, 0.9 * distance), np.clip(2.0 * error, -0.5, 0.5)])
                elif abs(yaw_error) > 0.04:
                    phase, desired = 'align_goal', np.array([0.0, np.clip(1.8 * yaw_error, -0.6, 0.6)])
                else:
                    phase, desired = 'stop_at_goal', np.zeros(2)
                if phase != last_phase:
                    events.append({'time_s': t, 'event': 'phase', 'phase': phase})
                    last_phase = phase
                command = previous_command + np.clip(desired - previous_command, [-0.02, -0.05], [0.02, 0.05])
                rates = [[(command[0] - command[1] * cfg['wheel_track_m'] / 2) / cfg['wheel_radius_m'],
                          (command[0] + command[1] * cfg['wheel_track_m'] / 2) / cfg['wheel_radius_m']]]
                robot.set_dof_velocity_targets(rates, dof_indices=indices)
                commands.append([step, t, *desired.tolist(), *command.tolist()])
                previous_command = command
                if phase == 'stop_at_goal' and np.linalg.norm(velocity[:2]) < 0.02 and abs(velocity[5]) < 0.05:
                    stable_time += 1 / cfg['control_hz']
                else:
                    stable_time = 0.0
            states.append([step, t, *position.tolist(), *q.tolist(), *velocity.tolist(),
                           *robot.get_dof_positions().numpy()[0].tolist(),
                           *robot.get_dof_velocities().numpy()[0].tolist(), *previous_command.tolist()])
            if step % 12 == 0:
                physics_before = SimulationManager.get_simulation_time()
                with Usd.EditContext(stage, stage.GetSessionLayer()):
                    await rep.orchestrator.step_async(delta_time=0.0, rt_subframes=capture_cfg['rt_subframes'], pause_timeline=False)
                physics_after = SimulationManager.get_simulation_time()
                if abs(physics_after - physics_before) > 1e-5:
                    raise RuntimeError('Rendering unexpectedly advanced physics')
                rgb_data, _ = front.get_data('rgb')
                depth_data, _ = front_depth.get_data('distance_to_image_plane')
                third_data, _ = overview.get_data('rgb')
                if any(value is None for value in (rgb_data, depth_data, third_data)):
                    raise RuntimeError('Camera output missing after warmup')
                rgb = rgb_data.numpy().astype(np.uint8)[..., :3]
                rgb = np.asarray(reconstruct_rgb(rgb, capture_cfg))
                depth = depth_data.numpy().squeeze()
                if rgb.shape != (480, 640, 3) or depth.shape != (480, 640):
                    raise RuntimeError(f'Unexpected RGB-D shapes: {rgb.shape}, {depth.shape}')
                third = third_data.numpy().astype(np.uint8)[..., :3]
                valid = np.isfinite(depth) & (depth >= 0.2) & (depth <= 8)
                if rgb.mean() < 30 or third.mean() < 30 or valid.mean() < 0.2:
                    raise RuntimeError('Camera quality check failed')
                index = len(frame_records)
                filename = f'frame_{index:05d}.png'
                Image.fromarray(rgb).save(output / 'rgb' / filename)
                Image.fromarray(third).save(output / 'third_person' / filename)
                encoded = np.zeros(depth.shape, dtype=np.uint16)
                encoded[valid] = np.rint(depth[valid] * 1000).astype(np.uint16)
                Image.fromarray(encoded).save(output / 'depth_mm' / filename)
                frame_records.append({'index': index, 'physics_step': step, 'time_s': t,
                                      'engine_time_s': physics_before, 'command_vw': previous_command.tolist(),
                                      'position_m': position.tolist(), 'orientation_wxyz': q.tolist(),
                                      'phase': last_phase, 'distance_to_goal_m': distance,
                                      'rgb_mean': float(rgb.mean()), 'third_person_mean': float(third.mean()),
                                      'valid_depth_fraction': float(valid.mean())})
                if index % 10 == 0:
                    write_json(progress_path, {'status': 'recording', 'episode_id': episode_id,
                                              'directory': str(output), 'frames': index + 1,
                                              'simulation_time_s': t, 'phase': last_phase,
                                              'distance_to_goal_m': distance})
                if stable_time >= 1.0:
                    outcome = 'success'
                    break
            SimulationManager.step(update_fabric=True)
        position, q, yaw, velocity = read_state()
        np.savez_compressed(output / 'trajectory.npz', states=np.asarray(states), commands=np.asarray(commands))
        (output / 'frames.jsonl').write_text(''.join(json.dumps(item) + '\n' for item in frame_records))
        (output / 'events.jsonl').write_text(''.join(json.dumps(item) + '\n' for item in events))
        calibration = json.loads((data / 'calibration/front_rgbd.json').read_text())
        calibration['camera_path'] = cfg['camera_path']
        calibration['base_from_camera_usd_row_vector'] = [list(row) for row in camera_from_base]
        calibration.pop('world_from_camera_usd_row_vector', None)
        calibration['rgb_reconstruction'] = capture_cfg
        calibration['rgb_reconstruction_note'] = 'Explicit spatial antialiasing; not a measured camera PSF; native-grid depth unchanged'
        write_json(output / 'calibration.json', calibration)
        report = {
            'episode_id': episode_id, 'outcome': outcome, 'mode': cfg['mode'],
            'control_source': 'expert_demo_feedback', 'robot_pose_written_during_execution': False,
            'goal_position_xy_m': goal.tolist(), 'goal_yaw_rad': target_yaw,
            'start_position_m': start_position.tolist(), 'final_position_m': position.tolist(),
            'final_yaw_rad': yaw, 'position_error_m': float(np.linalg.norm(position[:2] - goal)),
            'heading_error_deg': math.degrees(abs(math.atan2(math.sin(yaw - target_yaw), math.cos(yaw - target_yaw)))),
            'final_velocity_world': velocity.tolist(), 'frames': len(frame_records),
            'duration_sim_s': frame_records[-1]['time_s'] if frame_records else 0,
            'capture_wall_elapsed_s': time.perf_counter() - capture_wall_start,
            'rgb_render_profile': capture_cfg,
            'render_description': 'Physical wheel-driven recording | 4x spatial sampling + low-pass reconstruction | estimated chassis',
            'engine_elapsed_s': SimulationManager.get_simulation_time() - physics_start,
            'physics_hz': 120, 'control_hz': 30, 'observation_hz': 10,
            'state_columns': ['physics_step', 'time_s', 'x', 'y', 'z', 'qw', 'qx', 'qy', 'qz',
                              'vx_world', 'vy_world', 'vz_world', 'wx_world', 'wy_world', 'wz_world',
                              'left_position_rad', 'right_position_rad', 'left_velocity_rad_s', 'right_velocity_rad_s',
                              'command_v_m_s', 'command_w_rad_s'],
            'command_columns': ['physics_step', 'time_s', 'desired_v', 'desired_w', 'applied_v', 'applied_w'],
            'contact_reports_received': contact_count, 'obstacle_contacts': contacts,
            'obstacle_overlap_paths': sorted(collision_paths), 'parameters': cfg,
            'data_status': 'Recording demonstration; not part of the validated training dataset',
        }
        write_json(output / 'episode.json', report)
        destination = data / ('episodes' if outcome == 'success' else 'failed') / episode_id
        output.rename(destination)
        report['directory'] = str(destination)
        write_json(data / 'validation/demo_recording_result.json', report)
        write_json(progress_path, {'status': 'complete', **report})
        print(json.dumps(report, indent=2))
        return report
    except Exception as error:
        failure = {'status': 'error', 'episode_id': episode_id,
                   'error': str(error), 'traceback': traceback.format_exc(), 'frames': len(frame_records)}
        write_json(output / 'episode.json', failure)
        if states:
            np.savez_compressed(output / 'trajectory.npz', states=np.asarray(states), commands=np.asarray(commands))
        destination = data / 'failed' / episode_id
        output.rename(destination)
        write_json(progress_path, {**failure, 'directory': str(destination)})
        raise
    finally:
        robot.set_dof_velocity_targets([[0.0, 0.0]], dof_indices=indices)
        timeline.pause()
        timeline.commit()
        timeline.set_auto_update(True)
        subscription = None
        for sensor in sensors:
            product = sensor.render_product.GetPath()
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                sensor.__del__()
            settings = stage.GetPrimAtPath('/Render/OmniverseGlobalRenderSettings')
            if settings:
                for layer in (stage.GetRootLayer(), stage.GetSessionLayer()):
                    with Usd.EditContext(stage, layer):
                        settings.GetRelationship('products').RemoveTarget(product)
