"""Reuse the previous kitchen workstations in the imported, measured classroom.

Authors independent proposal layers only. Run with OpenUSD Python; never edits
exports, registered classroom scenes, or navigation releases.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdUtils


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def geometry(stage, prim):
    mesh = UsdGeom.Mesh(prim)
    matrix = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0))
    return np.asarray(mesh.GetPointsAttr().Get()) @ matrix[:3, :3] + matrix[3, :3], matrix


def tight_bounds(prim, relative_to):
    """Avoid inflating bounds by aligning to world axes and then rotating back."""
    inverse = UsdGeom.Xformable(relative_to).ComputeLocalToWorldTransform(0).GetInverse()
    clouds = []
    for child in Usd.PrimRange(prim):
        if child.IsA(UsdGeom.Mesh):
            points = np.asarray(UsdGeom.Mesh(child).GetPointsAttr().Get(), dtype=float)
        elif child.IsA(UsdGeom.Cube):
            half = float(UsdGeom.Cube(child).GetSizeAttr().Get()) / 2
            points = np.array([(x, y, z) for x in [-half, half] for y in [-half, half] for z in [-half, half]])
        else:
            continue
        if not points.size:
            continue
        matrix = np.asarray(UsdGeom.Xformable(child).ComputeLocalToWorldTransform(0) * inverse)
        q = points @ matrix[:3, :3] + matrix[3, :3]
        clouds.extend([q.min(0), q.max(0)])
    if not clouds:
        raise RuntimeError('No concrete geometry for ' + str(prim.GetPath()))
    clouds = np.asarray(clouds)
    return clouds.min(0), clouds.max(0)


def build(workspace, output):
    root, out = Path(workspace).resolve(), Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'source').mkdir()
    shutil.copy2(Path(__file__), out / 'source' / Path(__file__).name)
    baseline = root / 'reports/classroom_export_comparison_20261108_v5'
    old = root / 'classroom_scene/scenes/classroom_v1.usda'
    inputs = [old, *(baseline / f'{v}_lit.usda' for v in ['isaac_sim', 'high_detail'])]
    hashes = {str(p): sha(p) for p in inputs}
    classroom = Usd.Stage.Open(str(baseline / 'isaac_sim_lit.usda'))
    floor = next(p for p in classroom.Traverse() if p.IsA(UsdGeom.Mesh) and '/Floor___solid_gray_blue/' in str(p.GetPath()))
    points, matrix = geometry(classroom, floor)
    ex = matrix[0, :3].copy()
    ex[2] = 0
    ex /= np.linalg.norm(ex)
    ey = np.cross([0, 0, 1], ex)
    projected = np.column_stack([points @ ex, points @ ey, points[:, 2]])
    lo, hi = projected.min(0), projected.max(0)
    origin = ex * lo[0] + ey * lo[1] + np.array([0, 0, hi[2]])
    yaw = math.degrees(math.atan2(ex[1], ex[0]))
    room_matrix = Gf.Matrix4d(1.)
    for row, values in enumerate([ex, ey, np.array([0, 0, 1]), origin]):
        room_matrix.SetRow(row, Gf.Vec4d(*map(float, values), 1. if row == 3 else 0.))
    anchors = {}
    for name, fragment in [('blackboard', '/Blackboard___dark_green_black/'), ('door_glass', '/Door_glass___soft_daylight/')]:
        prim = next(p for p in classroom.Traverse() if p.IsA(UsdGeom.Mesh) and fragment in str(p.GetPath()))
        points, _ = geometry(classroom, prim)
        points = points - origin
        q = np.column_stack([points @ ex, points @ ey, points[:, 2]])
        anchors[name] = dict(prim=str(prim.GetPath()), minimum_m=q.min(0).tolist(), maximum_m=q.max(0).tolist())

    # Copy only the original workstations and their own Looks scope. Keeping the
    # common /World reference root preserves material and joint target remapping.
    old_stage = Usd.Stage.Open(str(old))
    asset_path = out / 'previous_workstations_static.usda'
    asset = Usd.Stage.CreateNew(str(asset_path))
    UsdGeom.SetStageMetersPerUnit(asset, 1.)
    UsdGeom.SetStageUpAxis(asset, 'Z')
    asset.SetDefaultPrim(UsdGeom.Xform.Define(asset, '/World').GetPrim())
    def remap(path):
        resolved = (old.parent / path).resolve()
        return str(resolved) if resolved.is_file() else path
    remapped = Sdf.Layer.CreateAnonymous()
    remapped.TransferContent(old_stage.GetRootLayer())
    UsdUtils.ModifyAssetPaths(remapped, remap)
    for branch in ['Looks', 'Workstations']:
        if not Sdf.CopySpec(remapped, '/World/' + branch, asset.GetRootLayer(), '/World/' + branch):
            raise RuntimeError('Failed to copy original workstation branch')
    # Make static physics explicit, including instance descendants; source assets
    # and original hinged fridge scene are left intact.
    deinstanced = 0
    while True:
        instances = [p for p in asset.Traverse() if p.IsInstance()]
        if not instances:
            break
        for prim in instances:
            prim.SetInstanceable(False)
            deinstanced += 1
    frozen, joints = 0, 0
    for prim in list(asset.Traverse()):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
            frozen += 1
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        if prim.IsA(UsdPhysics.Joint):
            prim.SetActive(False)
            joints += 1
        if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
            UsdPhysics.MeshCollisionAPI(prim).CreateApproximationAttr('none')
    asset.GetRootLayer().Save()
    assert not asset.GetCompositionErrors()

    layout_path = out / 'kitchen_layout.usda'
    layout = Usd.Stage.CreateNew(str(layout_path))
    UsdGeom.SetStageMetersPerUnit(layout, 1.)
    UsdGeom.SetStageUpAxis(layout, 'Z')
    layout.SetDefaultPrim(UsdGeom.Xform.Define(layout, '/World').GetPrim())
    frame = UsdGeom.Xform.Define(layout, '/World/KitchenRoomFrame')
    frame.AddTransformOp().Set(room_matrix)
    mount = UsdGeom.Xform.Define(layout, '/World/KitchenRoomFrame/KitchenCorner')
    mount.GetPrim().GetReferences().AddReference(asset_path.name, '/World')
    # Rotate the old NE-facing L by 180 degrees into the room's far-door SW corner.
    # Actual room axes are rotated 5.74 degrees from global XY.
    inset_x, inset_y = .12, .25
    mount.AddTranslateOp().Set(Gf.Vec3d(2.65 + inset_x, 5.85 + inset_y, 0))
    mount.AddRotateZOp().Set(180.)
    lights = [p for p in classroom.Traverse() if p.HasAPI(UsdLux.LightAPI)]
    assert len(lights) == 17
    for prim in lights:
        layout.OverridePrim(prim.GetPath()).CreateAttribute('inputs:exposure', Sdf.ValueTypeNames.Float).Set(6.)
    layout.GetRootLayer().Save()
    built = {}
    for variant in ['isaac_sim', 'high_detail']:
        path = out / f'scene_{variant}.usda'
        stage = Usd.Stage.CreateNew(str(path))
        stage.GetRootLayer().subLayerPaths = [layout_path.name, str(baseline / f'{variant}_lit.usda')]
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        UsdGeom.SetStageUpAxis(stage, 'Z')
        stage.SetDefaultPrim(stage.GetPrimAtPath('/World'))
        stage.GetRootLayer().customLayerData = dict(scope='Independent kitchen-corner design proposal; no navigation acceptance',
            source_workstations=str(old), light_exposure_ev=6., camera_iso_for_preview=200)
        stage.GetRootLayer().Save()
        assert not stage.GetCompositionErrors()
        assert sum(p.HasAPI(UsdLux.LightAPI) for p in stage.Traverse()) == 17
        assert not any(p.IsA(UsdGeom.Camera) for p in stage.Traverse())
        built[variant] = str(path)

    stage = Usd.Stage.Open(built['isaac_sim'])
    frame = stage.GetPrimAtPath('/World/KitchenRoomFrame')
    objects = []
    labels = dict(TableA='工作台 A／冰箱台', TableB='工作台 B／案板台', MiniFridge='原桌面小冰箱',
                  CuttingBoard='原案板', Sink='原水槽／龙头', SinkFrame='原独立洗手架')
    for name, label in labels.items():
        prim = stage.GetPrimAtPath('/World/KitchenRoomFrame/KitchenCorner/Workstations/' + name)
        lower, upper = tight_bounds(prim, frame)
        objects.append(dict(id=name, label=label, minimum_m=lower.tolist(), maximum_m=upper.tolist(),
            center_m=((lower + upper) / 2).tolist(), size_m=(upper - lower).tolist(),
            colliders=sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(prim))))
    by_id = {r['id']: r for r in objects}
    # Initial geometric checks, not a full-body motion or native contact certificate.
    board_gap = anchors['blackboard']['minimum_m'][0] - max(v['maximum_m'][0] for v in objects)
    assert board_gap > .02, ('Blackboard projection overlap', board_gap)
    assert all(v['minimum_m'][0] > 0 and v['minimum_m'][1] > 0 for v in objects)
    assert by_id['MiniFridge']['minimum_m'][2] >= by_id['TableA']['maximum_m'][2]
    assert by_id['CuttingBoard']['minimum_m'][2] >= by_id['TableB']['maximum_m'][2]
    assert all(v['colliders'] > 0 for v in objects)
    turn = dict(center_xy_m=[1.9, 2.35], diameter_m=1.5, status='Design reservation only; no robot motion certification')
    for name in ['TableA', 'TableB', 'SinkFrame']:
        v = by_id[name]
        nearest = np.maximum(v['minimum_m'][:2], np.minimum(turn['center_xy_m'], v['maximum_m'][:2]))
        assert np.linalg.norm(np.asarray(turn['center_xy_m']) - nearest) > turn['diameter_m'] / 2
    manifest = dict(status='Independent scene layout proposal; static closed-door fridge; no robot spawned',
        room=dict(size_xy_m=(hi - lo)[:2].tolist(), origin_world_m=origin.tolist(), ex=ex.tolist(), ey=ey.tolist(), yaw_deg=yaw,
            coordinates='Room-local meters, origin at floor corner beside blackboard farthest from door; +X toward door wall, +Y away from blackboard'),
        scene_paths=built, anchors=anchors, objects=objects, blackboard_horizontal_gap_m=board_gap,
        previous_workstation_source=str(old), uniform_scale=1., deinstanced_roots=deinstanced,
        disabled_rigid_bodies=frozen, disabled_joints=joints, light_count=17, light_exposure_ev=6., camera_iso=200,
        reserve_turn_area=turn, sink_to_table_gap_m=by_id['SinkFrame']['minimum_m'][1] - by_id['TableB']['maximum_m'][1],
        fridge_door_reservation=dict(hinge_xy_m=[1.27, .875], radius_m=.50, angles_deg=[0, 100],
            scope='Conservative design envelope inherited from the old layout; no physical open-door simulation'),
        approach_points=[dict(target='MiniFridge', room_xy_m=[1.55, 1.85], heading_deg=-90),
            dict(target='CuttingBoard', room_xy_m=[1.65, 2.0], heading_deg=180),
            dict(target='Sink', room_xy_m=[1.65, 3.4], heading_deg=180)],
        main_aisle=dict(room_xy_centerline_m=[[9.55, 3.2], [2.85, 3.2]], width_m=1.5,
            scope='Reserved design strip; not a path planned by navigation'),
        physical_scale_note='Uses source export meter scale; no new independent tape/ruler measurement',
        utilities_note='Existing sink and frame reused; actual water supply/drain connection not surveyed',
        navigation_runs=0, semantic_model_calls=0, navigation_defaults_changed=False, input_sha256=hashes)
    for path, digest in hashes.items():
        assert sha(Path(path)) == digest
    save(out / 'layout.json', manifest)
    save(out / 'build_receipt.json', dict(passed=True, scene_composition_errors=[], static_layout_checks=True,
        source_files_unchanged=len(hashes), blackboard_horizontal_gap_m=board_gap,
        objects_with_colliders={o['id']: o['colliders'] for o in objects},
        source_snapshot_sha256=sha(out / 'source' / Path(__file__).name)))
    print(json.dumps(dict(output=str(out), objects=objects, blackboard_gap_m=board_gap), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--workspace', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    build(args.workspace, args.output)
