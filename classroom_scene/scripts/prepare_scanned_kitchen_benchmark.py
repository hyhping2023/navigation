"""Promote the approved scanned kitchen and author setup-only evaluation inputs.

Run with the Isaac host's OpenUSD Python. No policy, inference or motion runs.
The evaluation coordinate change is rigid: room (x,y) -> (3.17-x,6.25-y).
It preserves the existing station scoring normals without changing the layout.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
sys.dont_write_bytecode = True

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics

from design_scanned_kitchen_corner import room_triangles, intersections, tight_bounds


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    args = parser.parse_args()
    root = args.workspace.resolve()
    source = root / 'classroom_scene/designs/scanned_kitchen_corner_20261108_v4'
    dest = root / 'classroom_scene/maps/scanned_kitchen_v1'
    dest.mkdir(parents=True, exist_ok=False)
    layout = json.loads((source / 'layout.json').read_text())
    for name in ['kitchen_layout.usda', 'previous_workstations_static.usda']:
        shutil.copy2(source / name, dest / name)
    for variant in ['isaac_sim', 'high_detail']:
        shutil.copy2(root / f'reports/classroom_export_comparison_20261108_v5/{variant}_lit.usda',
                     dest / f'room_{variant}.usda')
        text = (source / f'scene_{variant}.usda').read_text()
        text = text.replace(str(root / f'reports/classroom_export_comparison_20261108_v5/{variant}_lit.usda'),
                            f'room_{variant}.usda')
        text = text.replace('Independent kitchen-corner design proposal; no navigation acceptance',
                            'Current evaluation environment; layout v4; no navigation results yet')
        (dest / f'environment_{variant}.usda').write_text(text)
    save(dest / 'layout.json', dict(layout, scene_paths={v: str(dest / f'environment_{v}.usda')
        for v in ['isaac_sim', 'high_detail']}, status='Current evaluation environment; original design layout unchanged'))

    # Compose only the robot and its materials before flattening; old room,
    # desks and station geometries are never copied into this robot asset.
    robot = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(robot, '/World')
    robot.SetDefaultPrim(robot.GetPrimAtPath('/World'))
    old = str(root / 'depth_method/scenes/classroom_femto_nav.usda')
    for name in ['L1Air', 'DemoMaterials', 'FemtoPreviewMaterials']:
        robot.DefinePrim('/World/' + name).GetReferences().AddReference(old, '/World/' + name)
    original = Usd.Stage.Open(old)
    selected_roots = ['/World/' + name for name in ['L1Air', 'DemoMaterials', 'FemtoPreviewMaterials']]
    restored_relationships = 0
    for path in selected_roots:
        for prim in Usd.PrimRange(original.GetPrimAtPath(path)):
            for relation in prim.GetRelationships():
                targets = relation.GetTargets()
                if targets and all(any(str(t).startswith(prefix + '/') or str(t) == prefix for prefix in selected_roots) for t in targets):
                    robot.OverridePrim(prim.GetPath()).CreateRelationship(relation.GetName()).SetTargets(targets)
                    restored_relationships += 1
    robot.Flatten().Export(str(dest / 'l1air_femto_frozen.usdc'))

    approved = Usd.Stage.Open(str(dest / 'environment_isaac_sim.usda'))
    assert not approved.GetCompositionErrors()
    frame = approved.GetPrimAtPath('/World/KitchenRoomFrame')
    room_matrix = UsdGeom.Xformable(frame).ComputeLocalToWorldTransform(0)
    room_to_eval = Gf.Matrix4d(-1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0, 3.17, 6.25, 0, 1)
    alignment = room_matrix.GetInverse() * room_to_eval

    stage = Usd.Stage.CreateNew(str(dest / 'navigation.usda'))
    UsdGeom.Xform.Define(stage, '/World')
    stage.SetDefaultPrim(stage.GetPrimAtPath('/World'))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    stage.SetTimeCodesPerSecond(120)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(21600)
    stage.GetRootLayer().subLayerPaths = ['l1air_femto_frozen.usdc', 'previous_workstations_static.usda']
    UsdGeom.Xform.Define(stage, '/World/Room')
    align = UsdGeom.Xform.Define(stage, '/World/Room/ScanAlign')
    align.AddTransformOp().Set(alignment)
    stage.DefinePrim('/World/Room/ScanAlign/Source').GetReferences().AddReference(
        'environment_isaac_sim.usda', '/World/ClassroomAxis')
    physics = UsdPhysics.Scene.Define(stage, '/World/PhysicsScene')
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    physics.CreateGravityMagnitudeAttr(9.81)

    # A continuous floor primitive is required by the existing fixed-start
    # protocol. Prove that the imported top surface really is one rectangle
    # (two triangles with four shared corner vertices), rather than trusting
    # an arbitrary floor bounding box or filling a hole.
    triangles, owners = room_triangles(approved, frame)
    floor_ids = [i for i, owner in enumerate(owners) if '/Floor___' in owner]
    floor = triangles[floor_ids]
    top = floor[np.max(abs(floor[:, :, 2]), axis=1) < 1e-5]
    width, height = layout['room']['size_xy_m']
    points = np.unique(np.round(top[:, :, :2].reshape(-1, 2), 6), axis=0)
    expected = np.array([[0, 0], [0, height], [width, 0], [width, height]])
    u, v = top[:, 1, :2] - top[:, 0, :2], top[:, 2, :2] - top[:, 0, :2]
    areas = abs(u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0]) / 2
    assert len(top) == 2 and points.shape == (4, 2)
    assert np.allclose(points, expected, atol=2e-5) and abs(areas.sum() - width * height) < 1e-4
    # Require a shared diagonal and both sides of that diagonal.
    common = set(map(tuple, np.round(top[0, :, :2], 6))) & set(map(tuple, np.round(top[1, :, :2], 6)))
    assert len(common) == 2 and all(a > 1 for a in areas)
    shared = np.asarray(list(common))
    assert np.allclose(abs(shared[1] - shared[0]), [width, height], atol=2e-5)
    original_floor_path = owners[floor_ids[0]]
    mapped = original_floor_path.replace('/World/ClassroomAxis', '/World/Room/ScanAlign/Source')
    # Keep the original visible mesh and its material; replace only its
    # collision shape with the proven congruent slab, slightly below it.
    UsdPhysics.CollisionAPI(stage.OverridePrim(mapped)).CreateCollisionEnabledAttr(False)
    cube = UsdGeom.Cube.Define(stage, '/World/Room/Floor')
    cube.CreateSizeAttr(1)
    cube.AddTranslateOp().Set(Gf.Vec3d(3.17 - width / 2, 6.25 - height / 2, -.05))
    cube.AddScaleOp().Set(Gf.Vec3f(width, height, .1))
    cube.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    stage.GetRootLayer().Save()
    floor_bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy']).ComputeWorldBound(cube.GetPrim()).ComputeAlignedBox()
    assert not floor_bounds.IsEmpty() and abs(floor_bounds.GetMax()[2]) < 1e-7

    # Conservatively certify the ENTIRE sampled start rectangle, not just
    # its eight selected points. An axis-aligned square encloses the full
    # rotation disk, including 65 mm native padding and drift allowance.
    region = [[7.9, 1.15], [8.75, 2.05]]
    radius = .51
    low, high = .02, 1.15
    region_hits = intersections(triangles, owners,
        [region[0][0] - radius, region[0][1] - radius, low],
        [region[1][0] + radius, region[1][1] + radius, high], epsilon=0)
    assert not region_hits, region_hits[:3]
    assert region[0][0] > radius and region[0][1] > radius
    assert region[1][0] + radius < width and region[1][1] + radius < height
    for obj in layout['objects']:
        a, b = np.array(obj['minimum_m']), np.array(obj['maximum_m'])
        assert b[0] < region[0][0] - radius or a[0] > region[1][0] + radius or b[1] < region[0][1] - radius or a[1] > region[1][1] + radius

    # All six directed station pairs, twice each. Existing continuous-session
    # runner first approaches the source with real perception, then changes
    # the semantic goal without teleporting or injecting a prebuilt map.
    rng = np.random.default_rng(2026110801)
    categories = ['fridge', 'board', 'sink', 'board', 'sink', 'fridge', 'board', 'sink']
    definitions = {
        'fridge': dict(label='冰箱', room_surface_xy=[1.62, 1.0994382500648507], room_normal=[0, 1], prim='MiniFridge', room_arrival_xy=[1.62, 1.505]),
        'board': dict(label='案板', room_surface_xy=[1.2194382500648497, 2.15], room_normal=[1, 0], prim='CuttingBoard', room_arrival_xy=[1.625, 2.15]),
        'sink': dict(label='洗手架', room_surface_xy=[1.1949999880790712, 3.55], room_normal=[1, 0], prim='Sink', room_arrival_xy=[1.60, 3.55]),
    }
    for value in definitions.values():
        value['room_arrival_xy'] = [x + .3975*n for x, n in zip(value['room_surface_xy'], value['room_normal'])]
        value['surface_xy'] = [3.17 - value['room_surface_xy'][0], 6.25 - value['room_surface_xy'][1]]
        value['normal'] = [-v for v in value['room_normal']]
        value['asset_prim'] = '/World/Workstations/' + value.pop('prim')
        value['setup_and_scoring_only'] = True
    cases = []
    tasks = [(None, target) for target in categories]
    tasks += [(a, b) for repeat in range(2) for a in definitions for b in definitions if a != b]
    for i, (station, target) in enumerate(tasks):
        xy = rng.uniform(region[0], region[1]).tolist()
        yaw = float(rng.uniform(-math.pi, math.pi))
        group = 'station_transfer_continuous_session' if station else 'door_blackboard_random_cold_start'
        case = dict(id=f'kitchen20_{i + 1:02d}', group=group,
            start_room_xy_m=xy, start_room_yaw_rad=yaw,
            start_xy=[3.17 - xy[0], 6.25 - xy[1]], start_yaw=math.atan2(math.sin(yaw + math.pi), math.cos(yaw + math.pi)),
            target=target, source_station=station, setup_and_scoring_only=True,
            declared_rotation_radius_m=.5, setup_sampling_radius_m=.51,
            task_zh=(f'从{definitions[station]["label"]}工作区转移到' if station else '环视后寻找并接近') + definitions[target]['label'],
            policy_goal_payload=dict(category=target), status='not_run')
        goal = definitions[target]['room_arrival_xy']
        case['evaluation_goal_xy'] = [3.17 - goal[0], 6.25 - goal[1]]
        if station:
            goal = definitions[station]['room_arrival_xy']
            case.update(warmup_category=station, no_teleport_after_warmup=True,
                source_arrival_zone_xy=[3.17 - goal[0], 6.25 - goal[1]],
                warmup_required=True, warmup_failure_counts_as_task_failure=True,
                retains_measured_map_and_pose=True)
        cases.append(case)
    frozen = root / 'depth_method/releases/rgbd-v2final/source'
    sys.path[:0] = [str(frozen / 'depth_method'), str(frozen / 'our_method')]
    from femto_dev.stage2_nav3d import load_nav3d
    policy = load_nav3d(frozen / 'depth_method/config/femto_depth_v2_staged_recovery_v18.json')
    boxes = policy['robot']['collision_boxes_base']
    body_radius = max(math.hypot(abs(b['center'][0]) + b['size'][0] / 2 + .065,
                                 abs(b['center'][1]) + b['size'][1] / 2 + .065) for b in boxes)
    assert body_radius < .5, body_radius
    manifest = dict(revision='scanned-kitchen20-v1', seed=2026110801,
        scene=str(dest / 'navigation.usda'), environment=str(dest / 'environment_isaac_sim.usda'),
        groups={'door_blackboard_random_cold_start': 8, 'station_transfer_continuous_session': 12},
        rotation_contract=dict(guaranteed_radius_m=.5, setup_sampling_radius_m=.51,
            fixed_arms=True, static_scene=True, full_turn_enclosing_radius_with_65mm_padding_m=body_radius),
        start_region_room_xy_m=region, station_definitions_eval_only=definitions,
        coordinate_transform=dict(room_to_evaluation='x=3.17-room_x; y=6.25-room_y; yaw=room_yaw+pi',
            rigid_only=True, scene_geometry_unchanged=True),
        policy_payload_keys=['rgb', 'depth_m', 'time_s', 'rgb_time_s', 'depth_time_s', 'sequence'],
        protocol=dict(total_cases=20, cold_start_cases=8, continuous_transfer_cases=12,
            transfer_pairs=6, repetitions_per_pair=2, automatic_retry=False,
            total_simulation_budget_per_case_s=120, startup_budget_s=45,
            warmup_included_in_total_budget=True, original_surface_scoring_unchanged=True,
            per_case_native_spawn_recheck_required=True, semantic_backend='live_SAM3.1',
            no_GT_map_or_goal_coordinates_to_policy=True),
        cases=cases, navigation_runs=0, native_certification_complete=False)
    save(dest / 'cases20.json', manifest)
    save(dest / 'geometry_preflight.json', dict(passed=True, scope='USD setup geometry; not native motion or navigation acceptance',
        entire_start_region_clear=True, start_region_room_xy_m=region,
        tested_enclosing_region_room_bounds_m=[[region[0][0] - radius, region[0][1] - radius, low],
            [region[1][0] + radius, region[1][1] + radius, high]],
        tested_room_triangles=len(triangles), region_surface_intersections=region_hits,
        furniture_enclosures_outside_region=True, support_rectangular_top_triangles=len(top),
        support_rectangle_area_m2=float(areas.sum()), floor_mesh_holes_filled=False,
        collision_slab_top_identical_to_proven_source_floor=True,
        full_turn_enclosing_radius_with_65mm_padding_m=body_radius, supported_cases=len(cases),
        native_per_case_recheck_required=True, navigation_runs=0, semantic_model_calls=0))
    assert not stage.GetCompositionErrors()
    dependencies = sorted(l.identifier for l in stage.GetUsedLayers() if not l.anonymous)
    assert not any('/classroom_scene/scenes/classroom_v' in p for p in dependencies)
    save(dest / 'build_receipt.json', dict(passed=True, scene=str(dest / 'navigation.usda'),
        composition_errors=[], dependencies=dependencies, policy_sources_changed=0,
        policy_parameters_changed=False, source_design=str(source), source_layout_sha256=sha(source / 'layout.json'),
        station_geometry_and_dimensions_unchanged=True, rigid_evaluation_coordinate_adapter=True,
        restored_robot_cross_root_relationships=restored_relationships,
        navigation_runs=0, semantic_model_calls=0,
        asset_sha256={p.name: sha(p) for p in dest.iterdir() if p.suffix in ['.usda', '.usdc', '.json']}))
    print(json.dumps(dict(passed=True, output=str(dest), cases=len(cases), dependencies=len(dependencies))))


if __name__ == '__main__':
    main()
