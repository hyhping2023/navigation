"""Compose the V6 mount and a robot-and-floor-only self-depth calibration scene."""
import argparse
import json
import math
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux


MOUNT = '/World/L1Air/DemoPhysics/Base/FemtoBoltMount'
BASE = MOUNT.rsplit('/', 1)[0]


def pitch_at(stage, name):
    camera = stage.GetPrimAtPath(f'{MOUNT}/{name}')
    matrix, _ = UsdGeom.XformCache().ComputeRelativeTransform(camera, stage.GetPrimAtPath(BASE))
    pitch = math.degrees(math.atan2(matrix[2][2], -matrix[2][0]))
    return pitch, list(matrix.ExtractTranslation())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial', type=Path)
    parser.add_argument('bootstrap', type=Path)
    parser.add_argument('--asset-profile', choices=['v6_pitch35', 'v6_shoulder35'], default='v6_shoulder35')
    args = parser.parse_args()
    trial = args.trial.resolve()
    assets = Path(__file__).resolve().parents[1] / 'assets' / args.asset_profile
    config = json.loads((assets / 'camera.json').read_bytes())
    scene = trial / 'scene_input.usda'
    layer = Sdf.Layer.FindOrOpen(str(scene))
    original = Usd.Stage.Open(layer)
    before = {name: pitch_at(original, name)[0] for name in ('RGB', 'Depth')}
    if before != {'RGB': 14., 'Depth': 20.}:
        raise ValueError(f'Unexpected original pitch {before}')
    original_copy = trial / 'scene_v5_preserved.usda'
    original_copy.write_bytes(scene.read_bytes())
    layer.subLayerPaths.insert(0, str(assets / 'mount.usda'))
    layer.Save()
    stage = Usd.Stage.Open(layer)
    expected = {'RGB': config['rgb_pitch_down_deg'], 'Depth': config['depth_pitch_down_deg']}
    composed = {}
    for name, pitch in expected.items():
        composed[name], xyz = pitch_at(stage, name)
        if not math.isclose(pitch, composed[name], abs_tol=1e-9) or not all(
                math.isclose(a, b, abs_tol=1e-9) for a, b in zip(xyz, config['mount_position_base_m'])):
            raise ValueError(f'Incorrect V6 asset transform {name}')
    if 'shoulder_z_base_m' in config:
        cache = UsdGeom.XformCache()
        torso = stage.GetPrimAtPath(BASE + '/FrozenVisual/SDKModel/Geometry/xarm_body_link0')
        for side, height in config['shoulder_z_base_m'].items():
            transform, _ = cache.ComputeRelativeTransform(torso.GetChild(f'xarm_{side}_link1'), stage.GetPrimAtPath(BASE))
            assert math.isclose(transform.ExtractTranslation()[2], height, abs_tol=1e-8)
    device = stage.GetPrimAtPath(f'{MOUNT}/DeviceProxy')
    assert device.GetAttribute('xformOp:rotateY').Get() == expected['RGB']
    if stage.GetCompositionErrors():
        raise ValueError(stage.GetCompositionErrors())

    request = json.loads(args.bootstrap.read_bytes())
    base = Gf.Matrix4d(*[x for row in request['bodies']['/World/L1Air/DemoPhysics/Base'] for x in row])
    for name in expected:
        prim = stage.GetPrimAtPath(f'{MOUNT}/{name}')
        relative, _ = UsdGeom.XformCache().ComputeRelativeTransform(prim, stage.GetPrimAtPath(MOUNT.rsplit('/', 1)[0]))
        request['cameras'][name]['matrix'] = [list(row) for row in relative * base]
    (trial / 'v6_template.json').write_text(json.dumps(request, indent=2) + '\n')

    calibration = Usd.Stage.CreateNew(str(trial / 'v6_self_calibration.usda'))
    calibration.GetRootLayer().subLayerPaths = ['./scene_input.usda']
    for name in ('Room', 'Workstations', 'Students'):
        prim = calibration.GetPrimAtPath('/World/' + name)
        if prim:
            calibration.OverridePrim(prim.GetPath()).SetActive(False)
    floor = UsdGeom.Cube.Define(calibration, '/World/CalibrationGround')
    floor.CreateSizeAttr(1.)
    floor.AddTranslateOp().Set(Gf.Vec3d(0., 0., -.01))
    floor.AddScaleOp().Set(Gf.Vec3f(30., 30., .02))
    floor.CreateDisplayColorAttr().Set([Gf.Vec3f(.5, .5, .5)])
    UsdLux.DomeLight.Define(calibration, '/World/CalibrationLight').CreateIntensityAttr(1000.)
    calibration.GetRootLayer().Save()
    (trial / 'v6_mount_validation.json').write_text(json.dumps(dict(
        before=before, composed=composed, camera_model=config, mount_layer=str(assets / 'mount.usda'),
        layers=len(stage.GetUsedLayers()), prims=sum(1 for _ in stage.Traverse()),
    ), indent=2) + '\n')


if __name__ == '__main__':
    main()
