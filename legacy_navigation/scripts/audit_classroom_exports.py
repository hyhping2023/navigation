"""Audit the two non-mobile classroom exports and author matched benchmark layers.

Run inside Isaac's USD environment. Source exports are always read-only.
"""
from pathlib import Path
import hashlib
import json
import time


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def audit_and_prepare(workspace, output, light_exposure_offset_ev=0.):
    import numpy as np
    from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics, PhysxSchema

    workspace, output = Path(workspace), Path(output)
    verification = json.loads((workspace / 'exports/isaac_sim/robot_sim_verification.json').read_text())
    inputs = {
        'high_detail': workspace / 'exports/high_detail/stage_full/classroom.usdc',
        'isaac_sim': workspace / 'exports/isaac_sim/stage_robot/classroom.usdc',
    }
    details = {}
    for variant, source in inputs.items():
        started = time.perf_counter()
        stage = Usd.Stage.Open(str(source))
        opened = time.perf_counter() - started
        if stage is None or stage.GetCompositionErrors():
            raise ValueError(f'USD composition failed: {source}')
        meshes, lights, types = {}, {}, {}
        axis=str(UsdGeom.GetStageUpAxis(stage))
        if axis not in ('Y','Z'):raise ValueError('Unsupported source up axis: '+axis)
        axis_degrees=90. if axis=='Y' else 0.
        axis_matrix=Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1,0,0),axis_degrees))
        bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy'])
        for prim in stage.Traverse():
            types[prim.GetTypeName()] = types.get(prim.GetTypeName(), 0) + 1
            if prim.IsA(UsdGeom.Mesh):
                mesh = UsdGeom.Mesh(prim)
                points = np.asarray(mesh.GetPointsAttr().Get())
                counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
                indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
                digest = hashlib.sha256()
                for array in (points, counts, indices):
                    digest.update(str(array.shape).encode())
                    digest.update(str(array.dtype).encode())
                    digest.update(array.tobytes())
                box = bounds.ComputeWorldBound(prim).ComputeAlignedBox()
                meshes[str(prim.GetPath())] = dict(
                    points=len(points), polygons=len(counts),
                    triangles=int(np.maximum(counts.astype(np.int64)-2, 0).sum()),
                    topology_and_points_sha256=digest.hexdigest(),
                    bound_min=list(box.GetMin()), bound_max=list(box.GetMax()),
                    canonical_world_transform=list(map(list,UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())*axis_matrix)),
                    collision=prim.HasAPI(UsdPhysics.CollisionAPI))
            if prim.HasAPI(UsdLux.LightAPI):
                attrs = {a.GetName(): a.Get() for a in prim.GetAttributes()
                         if a.GetName().startswith('inputs:')}
                def plain(v):
                    if v is None or isinstance(v, (str, int, float, bool)): return v
                    try: return list(v)
                    except TypeError: return str(v)
                lights[str(prim.GetPath())] = dict(
                    type=prim.GetTypeName(), inputs={k: plain(v) for k, v in attrs.items()},
                    visible=str(UsdGeom.Imageable(prim).ComputeVisibility()),
                    world_transform=list(map(list, UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())*axis_matrix)))
        floors = [(p, m) for p, m in meshes.items() if '/Floor___solid_gray_blue/' in p]
        if len(floors) != 1:
            raise ValueError(f'Expected one measured floor: {variant}, {len(floors)}')
        details[variant] = dict(source=str(source), usd_open_s=opened,
            meters_per_unit=UsdGeom.GetStageMetersPerUnit(stage),
            up_axis=axis, axis_correction_x_deg=axis_degrees, default_prim=str(stage.GetDefaultPrim().GetPath()),
            prim_types=types, mesh_count=len(meshes), points=sum(m['points'] for m in meshes.values()),
            polygons=sum(m['polygons'] for m in meshes.values()),
            triangles=sum(m['triangles'] for m in meshes.values()),
            materials=types.get('Material', 0), lights=lights, meshes=meshes,
            floor_path=floors[0][0], floor=floors[0][1],
            authored_colliders=sum(m['collision'] for m in meshes.values()))
        del stage
    a, b = details['high_detail'], details['isaac_sim']
    write_json(output/'raw_asset_audit.json', details)
    if a['meters_per_unit'] != 1. or b['meters_per_unit'] != 1.:
        raise ValueError('Unexpected units or axis')
    light_match = (a['lights'].keys()==b['lights'].keys() and all(
        a['lights'][k]['inputs']==b['lights'][k]['inputs'] and
        a['lights'][k]['type']==b['lights'][k]['type'] and
        np.allclose(a['lights'][k]['world_transform'],b['lights'][k]['world_transform'],atol=1e-6,rtol=0.)
        for k in a['lights']))
    if not light_match or len(a['lights']) != 17:
        raise ValueError('The two assets must have the same 17 original lights')
    shared_geometry = []
    for path, mesh in b['meshes'].items():
        match = a['meshes'].get(path)
        if match is None or match['topology_and_points_sha256'] != mesh['topology_and_points_sha256']:
            raise ValueError(f'Changed retained mesh: {path}')
        if not np.allclose(match['canonical_world_transform'],mesh['canonical_world_transform'],atol=1e-6,rtol=0.):
            raise ValueError('Changed canonical placement: '+path)
        shared_geometry.append(path)
    translation = verification['units']['simulation_translation_m']
    floor_min = np.array(b['floor']['bound_min']) + translation
    floor_max = np.array(b['floor']['bound_max']) + translation
    poses = []
    cx, cy = ((floor_min + floor_max) / 2)[:2]
    dx, dy = (floor_max-floor_min)[:2] * .27
    for eye, target in [
        ((cx,cy-dy,1.1),(cx,cy+dy,1.1)),
        ((cx+dx,cy,1.1),(cx-dx,cy,1.1)),
        ((cx,cy+dy,1.1),(cx,cy-dy,1.1)),
        ((cx-dx,cy,1.1),(cx+dx,cy,1.1)),
    ]:
        poses.append(dict(eye=list(map(float,eye)), target=list(map(float,target))))
    colliders = verification['physics']['static_triangle_mesh_colliders']
    for variant, source in inputs.items():
        target = output / f'{variant}_matched.usda'
        stage = Usd.Stage.CreateNew(str(target))
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        world = UsdGeom.Xform.Define(stage, '/World')
        stage.SetDefaultPrim(world.GetPrim())
        alignment=UsdGeom.Xform.Define(stage,'/World/ClassroomAxis')
        alignment.AddTranslateOp().Set(Gf.Vec3d(*translation))
        alignment.AddRotateXOp().Set(details[variant]['axis_correction_x_deg'])
        classroom = UsdGeom.Xform.Define(stage, '/World/ClassroomAxis/Classroom')
        classroom.GetPrim().GetReferences().AddReference(str(source), '/Classroom')
        for path in colliders:
            prim = stage.GetPrimAtPath(path.replace('/World/Classroom/','/World/ClassroomAxis/Classroom/'))
            if not prim or not prim.IsA(UsdGeom.Mesh):
                raise ValueError('Missing matched collider '+path)
            UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('none')
        for p in stage.Traverse():
            if p.HasAPI(UsdLux.LightAPI):
                UsdGeom.Imageable(p).MakeVisible()
                if float(p.GetAttribute('inputs:intensity').Get() or 0.) <= 0:
                    raise ValueError('Original light has no emission: '+str(p.GetPath()))
                exposure=p.GetAttribute('inputs:exposure')
                exposure.Set(float(exposure.Get() or 0.)+float(light_exposure_offset_ev))
        physics = UsdPhysics.Scene.Define(stage, '/World/PhysicsScene')
        physics.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1))
        physics.CreateGravityMagnitudeAttr(9.81)
        api = PhysxSchema.PhysxSceneAPI.Apply(physics.GetPrim())
        api.CreateTimeStepsPerSecondAttr(120)
        api.CreateEnableGPUDynamicsAttr(False)
        for i in range(8):
            cube = UsdGeom.Cube.Define(stage, f'/World/PhysicsProbe/Box_{i:02d}')
            cube.CreateSizeAttr(.15)
            cube.AddTranslateOp().Set(Gf.Vec3d(float(cx+(i%4-1.5)*.4), float(cy+(i//4-.5)*.4),.6))
            cube.CreateVisibilityAttr('invisible')
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
            UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
            UsdPhysics.MassAPI.Apply(cube.GetPrim()).CreateMassAttr(1.)
            PhysxSchema.PhysxRigidBodyAPI.Apply(cube.GetPrim()).CreateSleepThresholdAttr(0.)
        for name, aspect, focal in [('RGB',1280/720,24.),('Depth',1.,18.)]:
            cam = UsdGeom.Camera.Define(stage, '/World/BenchmarkCamera/'+name)
            cam.CreateHorizontalApertureAttr(36.)
            cam.CreateVerticalApertureAttr(36./aspect)
            cam.CreateFocalLengthAttr(focal)
            cam.CreateClippingRangeAttr(Gf.Vec2f(.05,50.))
            cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*poses[0]['eye']),
                Gf.Vec3d(*poses[0]['target']),Gf.Vec3d(0,0,1)).GetInverse())
        stage.GetRootLayer().Save()
    result = dict(variants=details, identical_original_lights=light_match,
        shared_geometry_verified=shared_geometry, matched_static_colliders=colliders,
        matched_static_collider_count=len(colliders), dynamic_test_boxes=8,
        cameras=poses, floor_translation_m=translation,
        light_exposure_offset_ev=float(light_exposure_offset_ev),
        input_mutation=False, navigation_executions=0,
        physics_scope='Matched 10 macro static meshes and 8 dynamic boxes; microbubble colliders excluded from both',
        scale_note=verification['units']['absolute_scale'])
    write_json(output/'asset_audit.json', result)
    return result
