"""Build a new nominal Femto mounting preview; never alter a released scene."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

ROOT = Path(__file__).resolve().parents[2]
BASE = '/World/L1Air/DemoPhysics/Base'


def camera_matrix(position, pitch):
    p = math.radians(pitch)
    return Gf.Matrix4d(0, -1, 0, 0, math.sin(p), 0, math.cos(p), 0,
                       -math.cos(p), 0, math.sin(p), 0, *position, 1)


def material(stage, name, color, metallic=0.):
    m = UsdShade.Material.Define(stage, '/World/FemtoPreviewMaterials/'+name)
    shader = UsdShade.Shader.Define(stage, str(m.GetPath())+'/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.45)
    shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(metallic)
    m.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    return m


def cube(stage, path, pos, size, mat):
    c = UsdGeom.Cube.Define(stage, path); c.CreateSizeAttr(1)
    c.AddTranslateOp().Set(Gf.Vec3d(*pos)); c.AddScaleOp().Set(Gf.Vec3d(*size))
    UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(mat)
    return c


def make_camera(stage, path, position, pitch, hfov, vfov):
    c = UsdGeom.Camera.Define(stage, path)
    c.AddTransformOp().Set(camera_matrix(position, pitch))
    focal = 18.
    c.CreateFocalLengthAttr(focal)
    c.CreateHorizontalApertureAttr(2*focal*math.tan(math.radians(hfov/2)))
    c.CreateVerticalApertureAttr(2*focal*math.tan(math.radians(vfov/2)))
    c.CreateClippingRangeAttr(Gf.Vec2f(.01, 30.))
    return c


def main():
    p = argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True); a = p.parse_args()
    out = a.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    scene = out/'classroom_femto_mount_preview.usda'
    stage = Usd.Stage.CreateNew(str(scene))
    source = ROOT/'depth_method/scenes/classroom_depth_v1.usda'
    stage.GetRootLayer().subLayerPaths = [str(source)]
    UsdGeom.SetStageMetersPerUnit(stage, 1.); UsdGeom.SetStageUpAxis(stage, 'Z')
    stage.SetDefaultPrim(stage.GetPrimAtPath('/World'))
    disabled = [str(prim.GetPath()) for prim in stage.Traverse()
                if str(prim.GetPath()).startswith(BASE)
                and (prim.IsA(UsdGeom.Camera) or prim.GetName() == 'NavigationCameraHousing')]
    for path in sorted(disabled, key=lambda s:s.count('/'), reverse=True):
        stage.GetPrimAtPath(path).SetActive(False)
    dark = material(stage, 'Device', (.055, .065, .08), .2)
    black = material(stage, 'Front', (.012, .018, .025))
    lens = material(stage, 'Glass', (.015, .10, .15), .5)
    bracket = material(stage, 'Bracket', (.92, .32, .055))
    mount = BASE+'/FemtoBoltMount'
    UsdGeom.Xform.Define(stage, mount)
    cube(stage, mount+'/Backplate', (.072, 0, .974), (.012, .105, .080), bracket)
    cube(stage, mount+'/Standoff', (.086, 0, .974), (.028, .075, .016), bracket)
    device = UsdGeom.Xform.Define(stage, mount+'/DeviceProxy')
    device.AddTranslateOp().Set(Gf.Vec3d(.125, 0, .98)); device.AddRotateYOp().Set(14.)
    device.GetPrim().SetCustomDataByKey('geometryStatus', 'Nominal outer dimensions and illustrative lenses; not manufacturer CAD or hole pattern')
    cube(stage, str(device.GetPath())+'/Housing', (-.02013, 0, 0), (.04026, .11530, .06495), dark)
    cube(stage, str(device.GetPath())+'/FrontFace', (.0002, 0, 0), (.0005, .110, .059), black)
    for name, y, radius in [('RGBLens', -.027, .009), ('DepthLens', .027, .011), ('Illuminator', 0, .006)]:
        c = UsdGeom.Cylinder.Define(stage, str(device.GetPath())+'/'+name)
        c.CreateAxisAttr('X'); c.CreateRadiusAttr(radius); c.CreateHeightAttr(.001)
        c.AddTranslateOp().Set(Gf.Vec3d(.0006, y, 0)); UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(lens)
    # Coincident nominal centres isolate pitch/FOV tradeoffs; actual translation is unknown.
    make_camera(stage, mount+'/RGB', (.13, 0, .98), 14, 80, 51)
    make_camera(stage, mount+'/Depth', (.13, 0, .98), 20, 120, 120)
    for name, eye, target, ortho in [
        ('Front', (2, 0, .64), (0, 0, .55), True),
        ('Side', (0, -2, .64), (0, 0, .55), True),
        ('MountDetail', (.65, -.6, 1.20), (.075, 0, .96), False),
        ('ThreeQuarter', (1.6, -1.7, 1.3), (0, 0, .57), False),
    ]:
        c = UsdGeom.Camera.Define(stage, BASE+'/FemtoInspection/'+name)
        c.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0,0,1)).GetInverse())
        if ortho:
            c.CreateProjectionAttr('orthographic'); c.CreateHorizontalApertureAttr(15.5); c.CreateVerticalApertureAttr(11.625)
        else:
            c.CreateFocalLengthAttr(35.); c.CreateHorizontalApertureAttr(36.); c.CreateVerticalApertureAttr(27.)
        c.CreateClippingRangeAttr(Gf.Vec2f(.01, 30.))
    stage.GetRootLayer().customLayerData = {'scope': 'Static nominal camera mounting and view preview; no navigation evaluation', 'lidar': 'disabled', 'calibration': 'No real device intrinsics, distortion or optical-centre translation available'}
    stage.GetRootLayer().Save()
    cases = json.loads((ROOT/'classroom_scene/config/rgbd_cases_v4.json').read_text())
    poses = []
    for group, label in [('door', '教室门口'), ('desks', '课桌通道')]:
        case = next(c for c in cases['cases'] if c['group'] == group)
        poses.append({'id': group, 'label': label, 'xy': case['start_xy'], 'yaw': case['start_yaw']})
    for key, station in cases['stations'].items():
        poses.append({'id': key, 'label': station['label'], 'xy': station['goal_xy'], 'yaw': station['goal_yaw'], 'target_path': station['asset']})
    poses.insert(2, {'id':'fridge_approach', 'label':'冰箱识别观察位', 'xy':[1.25,3.20], 'yaw':math.pi/2,
                     'target_path':cases['stations']['fridge']['asset'],
                     'note':'Static visibility example before docking, not a commanded route or certified observation pose'})
    manifest = {
        'scope': 'new static nominal optical preview, not navigation or calibrated Femto data',
        'scene': str(scene), 'base': BASE, 'mount': mount,
        'position_base_m': [.13, 0, .98], 'depth_pitch_deg': 20, 'rgb_pitch_deg': 14,
        'comparison_depth_pitch_deg': [15,20,25],
        'rgb_hw': [720,1280], 'rgb_fov_deg': [80,51], 'depth_hw': [512,512],
        'depth_fov_deg': [120,120], 'depth_range_z_m': [.25,2.88],
        'depth_model': 'pinhole120_with_circular_validity_proxy_no_hardware_distortion',
        'depth_range_model': 'optical_Z_interval_proxy_not_manufacturer_edge_range_characterization',
        'depth_rgb_translation': 'coincident_nominal_centres_only_actual_extrinsic_unknown',
        'rgb_used_for': ['semantic_station_recognition', 'rgbd_visual_odometry_with_measured_depth'],
        'poses': poses, 'old_sensor_markers_disabled': disabled,
        'lidar_used': False, 'robot_factory_camera_present': False,
        'native_navigation_runs': 0, 'real_device_frames': 0,
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (out/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({'output':str(out), 'poses':len(poses), 'stage_errors':[str(e) for e in stage.GetCompositionErrors()]}))


if __name__ == '__main__': main()
