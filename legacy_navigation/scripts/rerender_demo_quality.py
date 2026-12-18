"""Re-render recorded physical poses; this is playback, not a new navigation run."""

import json
import os
import shutil
from pathlib import Path

import carb
import numpy as np
import omni.replicator.core as rep
import omni.timeline
import omni.usd
from PIL import Image
from isaacsim.core.experimental.prims import XformPrim
from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera
from pxr import Sdf, Usd, UsdPhysics

async def rerender_demo_quality(workspace: str | Path, source_episode: str | Path, output_name: str) -> str:
    """Re-render a physical recording with supersampled RGB; retain its original state and depth."""
    root = Path(workspace).resolve()
    data = Path(json.loads((root / 'config/collection.json').read_text())['data_root'])
    source = Path(source_episode).resolve()
    output = data / 'replay' / output_name
    output.mkdir(parents=True, exist_ok=True)
    (output / 'rgb').mkdir(exist_ok=True)
    for name in ['depth_mm', 'third_person', 'trajectory.npz', 'events.jsonl', 'calibration.json']:
        if not (output / name).exists():
            (output / name).symlink_to(os.path.relpath(source / name, output))
    frames = [json.loads(line) for line in (source / 'frames.jsonl').read_text().splitlines()]
    cfg = json.loads((root / 'config/recording_demo.json').read_text())
    context = omni.usd.get_context()
    timeline = omni.timeline.get_timeline_interface()
    timeline.stop()
    timeline.commit()
    await context.close_stage_async()
    source_layer = Sdf.Layer.FindOrOpen(cfg['scene'])
    source_layer.Reload()
    scene = root / 'scenes/kitchen_l1_demo_replay_quality.usda'
    source_layer.Export(str(scene))
    ok, error = await context.open_stage_async(str(scene))
    if not ok:
        raise RuntimeError(error)
    stage = context.get_stage()
    stage.SetEditTarget(stage.GetRootLayer())
    for prim in stage.Traverse():
        if prim.GetPath().HasPrefix('/World/L1Air'):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr().Set(False)
            if prim.IsA(UsdPhysics.Joint):
                prim.SetActive(False)
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    stage.GetRootLayer().Save()
    base = XformPrim(cfg['base_path'], reset_xform_op_properties=True)
    settings = carb.settings.get_settings()
    old_spp = settings.get('/rtx/rtpt/spp')
    settings.set('/rtx/rtpt/spp', 4)
    progress = data / 'validation/window_flicker/rerender_progress.json'
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        sensor = CameraSensor(RtxCamera(cfg['camera_path'], tick_rate=0, reset_xform_op_properties=False),
                              resolution=(960, 1280), annotators=['rgb'])
        product = sensor.render_product.GetPrim()
        product.ApplyAPI('OmniRtxPostDebugSettingsAPI_1')
        product.GetAttribute('omni:rtx:post:aa:op').Set('rtxaa')
        product.GetAttribute('omni:rtx:post:dlss:execMode').Set('quality')
    product_path = sensor.render_product.GetPath()
    try:
        for index, frame in enumerate(frames):
            # The source was physically executed. Pose restoration is only used for this visual replay.
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                base.set_world_poses(positions=[frame['position_m']], orientations=[frame['orientation_wxyz']])
                await rep.orchestrator.step_async(delta_time=0.0, rt_subframes=8, pause_timeline=True)
            image, _ = sensor.get_data('rgb')
            if image is None:
                raise RuntimeError('Missing replay RGB')
            rgb = image.numpy()[..., :3].astype(np.uint8)
            Image.fromarray(rgb).resize((640, 480), Image.Resampling.LANCZOS).save(output / 'rgb' / f'frame_{index:05d}.png')
            if index % 10 == 0:
                progress.write_text(json.dumps({'status': 'rendering', 'frames': index+1, 'total': len(frames),
                                                 'directory': str(output)}, indent=2) + '\n')
        shutil.copy2(source / 'frames.jsonl', output / 'frames.jsonl')
        episode = json.loads((source / 'episode.json').read_text())
        episode['source_episode'] = str(source)
        episode['render_mode'] = 'Recorded physical trajectory replay; no new navigation trial'
        episode['render_description'] = 'Replay of a physical wheel-driven trajectory | 2x supersampling + DLAA | estimated chassis'
        episode['render_profile'] = {'native_resolution_hw': [960,1280], 'output_resolution_hw': [480,640],
                                     'anti_aliasing': 'DLAA', 'spp': 4, 'rt_subframes': 8,
                                     'rgb_downsample': 'Lanczos',
                                     'depth_and_third_person': 'Unmodified source physical recording'}
        (output / 'episode.json').write_text(json.dumps(episode, indent=2) + '\n')
        progress.write_text(json.dumps({'status': 'complete', 'frames': len(frames), 'directory': str(output)}, indent=2) + '\n')
        print('Quality replay completed:', output)
    finally:
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            sensor.__del__()
        for layer in (stage.GetRootLayer(), stage.GetSessionLayer()):
            with Usd.EditContext(stage, layer):
                prim = stage.GetPrimAtPath('/Render/OmniverseGlobalRenderSettings')
                if prim:
                    prim.GetRelationship('products').RemoveTarget(product_path)
        if old_spp is not None:
            settings.set('/rtx/rtpt/spp', old_spp)
    return str(output)
