"""Run inside Isaac Sim (Script Editor or the localhost Python server)."""
from pathlib import Path
import json
import os

import omni.kit.app
from pxr import Usd, UsdGeom, UsdPhysics

ROOT = Path(os.environ.get('WORKSPACE_DIR', Path(__file__).resolve().parents[1]))
manager = omni.kit.app.get_app().get_extension_manager()
for extension in ('omni.scene.optimizer.core', 'isaacsim.robot.schema', 'isaacsim.asset.importer.urdf'):
    manager.set_extension_enabled_immediate(extension, True)

from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

config = URDFImporterConfig(
    urdf_path=str(ROOT / 'generated/l1_air/l1_air.urdf'),
    usd_path=str(ROOT / 'generated/l1_air/usd'),
    merge_fixed_joints=True,
    fix_base=False,
    collision_from_visuals=False,
    allow_self_collision=False,
    robot_type='Mobile Manipulators',
    joint_drive_type='force',
    joint_target_type='position',
    override_joint_stiffness=100.0,
    override_joint_damping=10.0,
)
output = URDFImporter(config).import_urdf()
if not output or not Path(output).is_file():
    raise RuntimeError(f'URDF importer did not produce a USD file: {output}')
stage = Usd.Stage.Open(output)
stage.GetDefaultPrim().GetVariantSet('Physics').SetVariantSelection('physx')
stage.GetRootLayer().Save()
bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render']).ComputeWorldBound(
    stage.GetDefaultPrim()).ComputeAlignedRange()
report = {
    'usd': output,
    'meters_per_unit': UsdGeom.GetStageMetersPerUnit(stage),
    'up_axis': str(UsdGeom.GetStageUpAxis(stage)),
    'root': str(stage.GetDefaultPrim().GetPath()),
    'bounds_min': list(bounds.GetMin()),
    'bounds_max': list(bounds.GetMax()),
    'rigid_bodies': sum(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in stage.Traverse()),
    'joints': sum(p.IsA(UsdPhysics.Joint) for p in stage.Traverse()),
    'wheel_joints': [],
}
(ROOT / 'generated/l1_air/import_report.json').write_text(json.dumps(report, indent=2))
config_path = ROOT / 'config/kitchen_nav.json'
if config_path.is_file():
    scene_config = json.loads(config_path.read_text(encoding='utf-8'))
    scene_config['robot_usd'] = str(Path(output).relative_to(ROOT))
    config_path.write_text(json.dumps(scene_config, indent=2), encoding='utf-8')
print(json.dumps(report, indent=2))
