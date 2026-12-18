"""Build the kitchen navigation stage using OpenUSD, retaining vendor assets.

Run with an OpenUSD Python interpreter, or via runpy inside Isaac Sim.
"""
from pathlib import Path
import argparse
import json
import os

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdUtils


def prepare_kitchen_layers(workspace, source):
    """Repair two stale source arcs in derivative layers with local dependencies."""
    folder = workspace / 'generated/kitchen'
    folder.mkdir(parents=True, exist_ok=True)
    sink_source = source.parent / 'Sink054/Sink054.usd'
    sink_output = folder / 'Sink054.usdc'
    main_output = folder / 'KitchenRoom.usdc'

    def clone(original, output):
        layer = Sdf.Layer.CreateAnonymous()
        layer.TransferContent(Sdf.Layer.FindOrOpen(str(original)))

        def remap(asset_path):
            candidate = (original.parent / asset_path).resolve()
            if candidate == sink_source.resolve():
                return os.path.relpath(sink_output, output.parent)
            if candidate.is_file():
                return os.path.relpath(candidate, output.parent)
            return asset_path  # Built-in MDL modules resolve through Kit.

        UsdUtils.ModifyAssetPaths(layer, remap)
        return layer

    sink = clone(sink_source, sink_output)
    material = sink.GetPrimAtPath('/root/Looks/particles_01')
    if material:
        material.referenceList.ClearEditsAndMakeExplicit()
        material.active = False
    sink.Export(str(sink_output))
    main = clone(source, main_output)
    wall = main.GetPrimAtPath('/root/Kitchen_Wall001_01')
    if wall:
        wall.payloadList.explicitItems = [Sdf.Payload(os.path.relpath(source.parent / 'Assets/Kitchen_Wall001.usd', folder))]
        wall.active = False
    main.Export(str(main_output))
    return main_output


def camera(stage, path, eye, target, up=(0, 0, 1), focal_length=18):
    cam = UsdGeom.Camera.Define(stage, path)
    transform = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(*up)).GetInverse()
    UsdGeom.Xformable(cam).AddTransformOp().Set(transform)
    cam.CreateFocalLengthAttr(focal_length)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 100))
    return cam


def build(workspace, config_path=None):
    workspace = Path(workspace).resolve()
    config_path = Path(config_path) if config_path else workspace / 'config/kitchen_nav.json'
    cfg = json.loads(config_path.read_text(encoding='utf-8'))
    kitchen_source = workspace / cfg['kitchen_usd']
    robot = workspace / cfg['robot_usd']
    output = workspace / cfg['output_usd']
    for source in (kitchen_source, robot):
        if not source.is_file():
            raise FileNotFoundError(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    kitchen = prepare_kitchen_layers(workspace, kitchen_source)
    stage = Usd.Stage.CreateNew(str(output))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetTimeCodesPerSecond(60)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(3600)
    world = UsdGeom.Xform.Define(stage, '/World').GetPrim()
    stage.SetDefaultPrim(world)
    env = UsdGeom.Xform.Define(stage, '/World/Kitchen').GetPrim()
    env.GetReferences().AddReference(os.path.relpath(kitchen, output.parent))

    # The vendor stage disables its front wall for a cutaway view. Restore the
    # original mesh, including its doorway, for a complete navigation room.
    front_wall = stage.GetPrimAtPath('/World/Kitchen/Kitchen_Wall002')
    if cfg.get('close_front_wall', True):
        if not front_wall:
            raise RuntimeError('Missing source front-wall mesh Kitchen_Wall002')
        front_wall.SetActive(True)
        UsdGeom.Imageable(front_wall).MakeVisible()
        front_wall.SetCustomDataByKey('navigation:frontWallRestored', True)
    elif front_wall:
        front_wall.SetActive(False)

    frozen_bodies = disabled_joints = 0
    wall_prefixes = ('/World/Kitchen/Kitchen_Wall001', '/World/Kitchen/Kitchen_Wall002')
    for prim in list(Usd.PrimRange(env)):
        if cfg['freeze_kitchen']:
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
                frozen_bodies += 1
            if prim.IsA(UsdPhysics.Joint):
                UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)
                prim.SetActive(False)
                disabled_joints += 1
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
                UsdPhysics.MeshCollisionAPI(prim).CreateApproximationAttr('none')
        # Keep static collisions on both wall meshes, including the restored front wall.
        if prim.IsA(UsdGeom.Mesh) and str(prim.GetPath()).startswith(wall_prefixes):
            UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('none')
    ceiling = stage.GetPrimAtPath('/World/Kitchen/Kitchen_Floor')
    if cfg['hide_ceiling'] and ceiling:
        UsdGeom.Imageable(ceiling).MakeInvisible()

    # Supplement the source's extremely thin floor with an invisible solid
    # collider. Top face is at z=-1 mm, below the original visible ground.
    floor = UsdGeom.Cube.Define(stage, '/World/FloorCollider')
    floor.CreateSizeAttr(1.0)
    floor.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.05, -0.041))
    floor.AddScaleOp().Set(Gf.Vec3f(5.27, 7.47, 0.08))
    floor.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
    physics = UsdPhysics.Scene.Define(stage, '/World/PhysicsScene')
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    physics.CreateGravityMagnitudeAttr(9.81)

    mount = UsdGeom.Xform.Define(stage, '/World/L1Air')
    mount.AddTranslateOp().Set(Gf.Vec3d(*cfg['robot_position_m']))
    mount.AddRotateZOp().Set(cfg['robot_yaw_deg'])
    mount.GetPrim().SetCustomDataByKey('navigation:chassisProvided', False)
    mount.GetPrim().SetCustomDataByKey('navigation:notes', cfg['notes'])
    model = UsdGeom.Xform.Define(stage, '/World/L1Air/SDKModel').GetPrim()
    model.GetReferences().AddReference(os.path.relpath(robot, output.parent))
    model.GetVariantSet('Physics').SetVariantSelection(cfg['robot_physics_variant'])

    camera(stage, '/World/Cameras/Interior', (1.65, -1.30, 1.65), (-0.35, 0.85, 0.72))
    camera(stage, '/World/Cameras/Overview', (0.2, 0.35, 7.0), (0.2, 0.35, 0), up=(0, 1, 0), focal_length=20)
    camera(stage, '/World/Cameras/Robot', (1.0, -1.40, 1.20), (-0.9, -0.95, 0.4), focal_length=18)
    inspection = camera(stage, '/World/Cameras/WallRepairInspection', (0, 1.45, 1.7),
                        (0, -1.74, 1.25), focal_length=13)
    inspection.CreateHorizontalApertureAttr(20.955)
    inspection.CreateVerticalApertureAttr(20.955 * 9 / 16)
    dome = UsdLux.DomeLight.Define(stage, '/World/NavigationDome')
    dome.CreateIntensityAttr(180)
    key = UsdLux.DistantLight.Define(stage, '/World/NavigationKey')
    key.CreateIntensityAttr(500)
    UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(15, -25, 25))
    stage.GetRootLayer().customLayerData = {
        'navigation': {'source': 'Lightwheel Kitchen + VLAIRobotics L1 Air SDK',
                       'mode': 'static kitchen; SDK robot geometry at zero pose',
                       'chassisProvided': False}
    }
    stage.GetRootLayer().Save()
    if stage.GetCompositionErrors():
        raise RuntimeError(f'Scene dependencies did not resolve: {stage.GetCompositionErrors()}')
    bounds = UsdGeom.BBoxCache(0, ['default', 'render']).ComputeWorldBound(model).ComputeAlignedRange()
    report = {
        'scene': str(output), 'kitchen': str(kitchen), 'robot': str(robot),
        'meters_per_unit': 1.0, 'up_axis': 'Z',
        'frozen_kitchen_bodies': frozen_bodies, 'disabled_kitchen_joints': disabled_joints,
        'static_colliders': sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in stage.Traverse()),
        'robot_bounds_min': list(bounds.GetMin()), 'robot_bounds_max': list(bounds.GetMax()),
        'robot_physics_variant': cfg['robot_physics_variant'], 'chassis_provided': False,
        'front_wall_active': bool(front_wall and front_wall.IsActive()),
        'notes': cfg['notes'],
    }
    (workspace / 'generated/scene_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    return str(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', default=os.environ.get('WORKSPACE_DIR', Path(__file__).resolve().parents[1]))
    parser.add_argument('--config', default=None)
    args = parser.parse_args()
    build(args.workspace, args.config)
