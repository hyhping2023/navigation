"""Assemble the vendor CAD chassis with the SDK body and arms for navigation.

The resulting USD and URDF are geometry/kinematic assets. Chassis inertia and
wheel drives require separate calibration before dynamic simulation.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt


ROOT = Path(__file__).resolve().parents[1]


def new_stage(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    layer = Sdf.Layer.FindOrOpen(str(path)) if path.exists() else Sdf.Layer.CreateNew(str(path))
    layer.Clear()
    stage = Usd.Stage.Open(layer)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    return stage


def material(stage, path, color, metallic=0.0):
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + '/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.52)
    shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(metallic)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    return mat


def cube(stage, path, center, extent, visible=False, mat=None):
    geom = UsdGeom.Cube.Define(stage, path)
    geom.CreateSizeAttr(1.0)
    geom.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    geom.AddScaleOp().Set(Gf.Vec3f(*map(float, extent)))
    if not visible:
        geom.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    if mat:
        UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(mat)
    UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
    return geom


def bounds(stage, prim):
    value = UsdGeom.BBoxCache(0, ['default', 'render']).ComputeWorldBound(prim).ComputeAlignedRange()
    return np.array([list(value.GetMin()), list(value.GetMax())])


def write_urdf(source, output, chassis_stl, chassis_bounds, cfg, mount_height, pad_height):
    robot = ET.parse(source).getroot()
    robot.set('name', 'l1_air_combined')
    robot.insert(0, ET.Comment('Geometry/kinematic assembly; chassis and adapter inertias are not calibrated.'))
    base = ET.SubElement(robot, 'link', name='base_link')
    visual = ET.SubElement(base, 'visual')
    ET.SubElement(ET.SubElement(visual, 'geometry'), 'mesh', filename=chassis_stl.name)
    center = chassis_bounds.mean(axis=0)
    extent = np.diff(chassis_bounds, axis=0)[0]
    collision = ET.SubElement(base, 'collision')
    ET.SubElement(collision, 'origin', xyz=' '.join(map(str, center)), rpy='0 0 0')
    ET.SubElement(ET.SubElement(collision, 'geometry'), 'box', size=' '.join(map(str, extent)))
    adapter = ET.SubElement(robot, 'link', name='assembly_adapter')
    xy = np.asarray(cfg['sdk_baseplate_xy_bounds_m'])
    adapter_center = [*xy.mean(axis=0), pad_height * 0.5]
    adapter_size = [*np.diff(xy, axis=0)[0], pad_height]
    for tag in ('visual', 'collision'):
        element = ET.SubElement(adapter, tag)
        ET.SubElement(element, 'origin', xyz=' '.join(map(str, adapter_center)), rpy='0 0 0')
        ET.SubElement(ET.SubElement(element, 'geometry'), 'box', size=' '.join(map(str, adapter_size)))
    for name, parent, child, height in (
        ('base_to_adapter', 'base_link', 'assembly_adapter', mount_height - pad_height),
        ('adapter_to_sdk_body', 'assembly_adapter', 'xarm_body_link0', pad_height),
    ):
        joint = ET.SubElement(robot, 'joint', name=name, type='fixed')
        ET.SubElement(joint, 'parent', link=parent)
        ET.SubElement(joint, 'child', link=child)
        ET.SubElement(joint, 'origin', xyz=f'0 0 {height}', rpy='0 0 0')
    ET.indent(robot, space='  ')
    ET.ElementTree(robot).write(output, encoding='utf-8', xml_declaration=True)


def build(workspace=ROOT, config_path=None):
    workspace = Path(workspace).resolve()
    config_path = Path(config_path) if config_path else workspace / 'config/l1_combined.json'
    cfg = json.loads(config_path.read_text())
    cad = workspace / cfg['cad_stl']
    sdk = workspace / cfg['sdk_usd']
    folder = workspace / cfg['generated_folder']
    folder.mkdir(parents=True, exist_ok=True)
    source_sha = hashlib.sha256(cad.read_bytes()).hexdigest()
    if source_sha != cfg['cad_sha256']:
        raise ValueError('CAD source changed; repeat the component and registration audit')
    rotation = np.asarray(cfg['rotation_cad_to_sdk'], dtype=float)
    translation = np.asarray(cfg['translation_cad_m_to_sdk_m'], dtype=float)
    if not np.allclose(rotation @ rotation.T, np.eye(3)) or not np.isclose(np.linalg.det(rotation), 1):
        raise ValueError('Expected a proper rigid rotation without scaling or reflection')

    # Select complete connected shells below the arm/gripper assembly, rather
    # than clipping triangles across the mast. Keep the camera above the lid.
    source_mesh = trimesh.load_mesh(cad, process=True)
    source_mesh.vertices *= cfg['cad_unit_scale_to_m']
    vertices = np.asarray(source_mesh.vertices)
    faces = np.asarray(source_mesh.faces)
    labels = trimesh.graph.connected_component_labels(source_mesh.face_adjacency, node_count=len(faces))
    component_top = np.full(labels.max() + 1, -np.inf)
    np.maximum.at(component_top, labels, vertices[faces][:, :, 1].max(axis=1))
    component_ids = np.flatnonzero(component_top < cfg['base_component_max_y_cutoff_m'])
    selected = np.isin(labels, component_ids)
    selected_faces = faces[selected]
    selected_labels = labels[selected]
    used_vertices, inverse = np.unique(selected_faces.reshape(-1), return_inverse=True)
    chassis_vertices = vertices[used_vertices]
    floor_y = float(chassis_vertices[:, 1].min())
    mount_height = float(-translation[2] - floor_y)
    pad_height = float(-translation[2] - cfg['cad_base_cover_y_m'])
    if not 0 < pad_height < 0.03:
        raise ValueError(f'Unexpected mounting gap: {pad_height}')
    chassis_vertices = chassis_vertices @ rotation.T + translation + np.array([0, 0, mount_height])
    chassis_faces = inverse.reshape(-1, 3)
    chassis_bounds = np.array([chassis_vertices.min(axis=0), chassis_vertices.max(axis=0)])
    chassis_mesh = trimesh.Trimesh(chassis_vertices, chassis_faces, process=False)
    chassis_stl = folder / 'chassis_visual.stl'
    chassis_mesh.export(chassis_stl)

    # Ground-contact components with circular YZ profiles are the two primary
    # wheels. This only classifies render material; it creates no wheel drives.
    wheel_ids = []
    wheel_measurements = []
    for component_id in component_ids:
        original = vertices[np.unique(faces[labels == component_id])]
        lo, hi = original.min(axis=0), original.max(axis=0)
        size = hi - lo
        if abs(lo[1] - floor_y) < 1e-4 and 0.09 < size[1] < 0.17 and abs(size[1] - size[2]) < 0.005:
            wheel_ids.append(int(component_id))
            center = ((lo + hi) * 0.5) @ rotation.T + translation + np.array([0, 0, mount_height])
            wheel_measurements.append({'component_id': int(component_id), 'center_m': center.tolist(),
                                       'radius_from_bounds_m': float((size[1] + size[2]) * 0.25)})
    if len(wheel_ids) != 2:
        raise ValueError(f'Expected the two ground-contact primary wheels, got {wheel_ids}')

    geometry_path = folder / 'chassis_geometry.usdc'
    geometry = new_stage(geometry_path)
    geometry_root = UsdGeom.Xform.Define(geometry, '/Chassis').GetPrim()
    geometry.SetDefaultPrim(geometry_root)
    geom = UsdGeom.Mesh.Define(geometry, '/Chassis/Visual')
    geom.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(chassis_vertices.astype(np.float32)))
    geom.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(chassis_faces), 3, dtype=np.int32)))
    geom.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(chassis_faces.reshape(-1).astype(np.int32)))
    geom.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(chassis_mesh.face_normals.astype(np.float32)))
    geom.SetNormalsInterpolation(UsdGeom.Tokens.uniform)
    geom.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    geom.CreateDoubleSidedAttr(True)
    geom.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(chassis_bounds.astype(np.float32)))
    shell_mat = material(geometry, '/Chassis/Materials/Shell', (0.20, 0.23, 0.28), metallic=0.25)
    tire_mat = material(geometry, '/Chassis/Materials/Tire', (0.018, 0.021, 0.025))
    UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(shell_mat)
    tire_faces = np.flatnonzero(np.isin(selected_labels, wheel_ids)).astype(np.int32)
    if len(tire_faces):
        subset = UsdGeom.Subset.CreateGeomSubset(geom, 'Tires', UsdGeom.Tokens.face,
                                               Vt.IntArray.FromNumpy(tire_faces), 'materialBind')
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(tire_mat)
    cube(geometry, '/Chassis/CollisionEnvelope', chassis_bounds.mean(axis=0), np.diff(chassis_bounds, axis=0)[0])
    geometry.GetRootLayer().Save()

    combined_path = folder / 'l1_air_combined.usda'
    combined = new_stage(combined_path)
    robot = UsdGeom.Xform.Define(combined, '/L1AirCombined').GetPrim()
    combined.SetDefaultPrim(robot)
    robot.SetCustomDataByKey('navigation:assemblyStatus', 'navigation geometry prototype; wheel dynamics uncalibrated')
    robot.SetCustomDataByKey('navigation:chassisProvided', True)
    chassis = UsdGeom.Xform.Define(combined, '/L1AirCombined/Chassis').GetPrim()
    chassis.GetReferences().AddReference(geometry_path.name)
    adapter_mat = material(combined, '/L1AirCombined/Materials/Adapter', (0.12, 0.13, 0.15), metallic=0.2)
    plate_xy = np.asarray(cfg['sdk_baseplate_xy_bounds_m'])
    cube(combined, '/L1AirCombined/AssemblyAdapter',
         [*plate_xy.mean(axis=0), mount_height - pad_height * 0.5],
         [*np.diff(plate_xy, axis=0)[0], pad_height], visible=True, mat=adapter_mat)
    sdk_model = UsdGeom.Xform.Define(combined, '/L1AirCombined/SDKModel')
    sdk_model.GetPrim().GetReferences().AddReference(os.path.relpath(sdk, folder))
    sdk_model.AddTranslateOp().Set(Gf.Vec3d(0, 0, mount_height))
    sdk_model.GetPrim().GetVariantSet('Physics').SetVariantSelection('none')
    combined.GetRootLayer().Save()
    combined_bounds = bounds(combined, robot)
    if combined.GetCompositionErrors():
        raise RuntimeError(str(combined.GetCompositionErrors()))

    urdf_path = folder / 'l1_air_combined.urdf'
    write_urdf(workspace / cfg['sdk_urdf'], urdf_path, chassis_stl, chassis_bounds, cfg, mount_height, pad_height)

    scene_path = workspace / cfg['output_scene']
    scene = new_stage(scene_path)
    scene.GetRootLayer().subLayerPaths = [os.path.relpath(workspace / cfg['base_scene'], scene_path.parent)]
    scene.SetDefaultPrim(scene.GetPrimAtPath('/World'))
    scene.OverridePrim('/World/L1Air/SDKModel').SetActive(False)
    scene_model = UsdGeom.Xform.Define(scene, '/World/L1Air/CombinedModel').GetPrim()
    scene_model.GetReferences().AddReference(os.path.relpath(combined_path, scene_path.parent))
    scene.OverridePrim('/World/L1Air').SetCustomDataByKey('navigation:chassisProvided', True)
    scene.OverridePrim('/World/L1Air').SetCustomDataByKey('navigation:notes',
        'CAD chassis + SDK body/arms; measured registration and procedural mounting adapter; static preview')
    cam = UsdGeom.Camera(scene.GetPrimAtPath('/World/Cameras/Robot'))
    camera_matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*cfg['camera_eye_m']),
        Gf.Vec3d(*cfg['camera_target_m']), Gf.Vec3d(0, 0, 1)).GetInverse()
    xf = UsdGeom.Xformable(cam)
    xf.ClearXformOpOrder()
    xf.AddTransformOp(opSuffix='combinedView').Set(camera_matrix)
    cam.CreateFocalLengthAttr(cfg.get('camera_focal_length_mm', 18))
    scene.GetRootLayer().customLayerData = {'navigation': {
        'mode': 'assembled CAD chassis and SDK body; static navigation preview',
        'chassisProvided': True, 'wheelDrivesConfigured': False}}
    scene.GetRootLayer().Save()
    if scene.GetCompositionErrors():
        raise RuntimeError(str(scene.GetCompositionErrors()))

    x0, y0 = combined_bounds[0, :2]
    x1, y1 = combined_bounds[1, :2]
    report = {
        'scene': str(scene_path), 'robot_usd': str(combined_path), 'robot_urdf': str(urdf_path),
        'cad_source': str(cad), 'cad_sha256': source_sha, 'sdk_source': str(sdk),
        'base_components': len(component_ids), 'base_triangles': len(chassis_faces),
        'extraction': 'Complete connected components with CAD Y max < 0.4 m; no sliced triangles or duplicated CAD arms.',
        'rotation_cad_to_sdk': rotation.tolist(), 'translation_cad_m_to_sdk_m': translation.tolist(),
        'cad_floor_y_m': floor_y, 'sdk_mount_height_m': mount_height,
        'procedural_adapter_height_m': pad_height, 'adapter_xy_bounds_m': plate_xy.tolist(),
        'chassis_bounds_m': chassis_bounds.tolist(), 'combined_bounds_m': combined_bounds.tolist(),
        'combined_extent_m': np.diff(combined_bounds, axis=0)[0].tolist(),
        'zero_pose_footprint_m': [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        'wheel_geometry_measurements': wheel_measurements,
        'registration_evidence': cfg['registration_evidence'],
        'physics_mode': 'static assembly; SDK Physics=none', 'composition_errors': [],
        'limitations': ['CAD-to-SDK registration is geometric, not manufacturer-confirmed hardware calibration.',
                       'Adapter is a procedural simulation mounting part, not a manufacturer CAD part.',
                       'Chassis/adapter inertias, wheel drives, cmd_vel, odometry and TF are not configured.',
                       'Footprint includes the SDK zero-pose arms; recalculate for other arm poses.'],
    }
    (folder / 'assembly_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', default=os.environ.get('WORKSPACE_DIR', ROOT))
    parser.add_argument('--config')
    args = parser.parse_args()
    build(args.workspace, args.config)
