"""Setup-only PhysX spawn/rotation clearance and RGB-D checks for kitchen20.

Teleports here initialize independent cases; never used between transfer legs.
No navigation policy or semantic model is imported and wheel targets stay zero.
"""
import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import traceback

OUT = Path(os.environ['KITCHEN20_CHECK_OUTPUT'])
ROOT = Path(os.environ['FEMTO_WORKSPACE'])
MAP = ROOT / 'classroom_scene/maps/scanned_kitchen_v1'
CASES = Path(os.environ.get('KITCHEN20_CHECK_CASES',
    str(ROOT / json.loads((ROOT/'classroom_scene/current_evaluation.json').read_text())['cases'])))
GPU = int(os.environ.get('KITCHEN20_CHECK_GPU', '4'))
if GPU == 2:
    raise ValueError('GPU 2 is excluded from classroom evaluations')
from isaacsim import SimulationApp

app = SimulationApp(dict(headless=True, active_gpu=GPU, physics_gpu=0, multi_gpu=False,
    renderer='RealTimePathTracing', anti_aliasing=3, sync_loads=True, fast_shutdown=True,
    extra_args=['--/app/extensions/excluded/0=isaacsim.robot.policy.examples',
        '--/isaac/startup/ros_bridge_extension=', '--/plugins/carb.tasking.plugin/threadCount=8',
        '--/plugins/omni.tbb.globalcontrol/maxThreadCount=8', '--/app/settings/persistent=false',
        '--/persistent/isaac/asset_root/timeout=0.5',
        '--/persistent/isaac/asset_root/retry_attempts=1']),
    experience='/home/ubuntu/isaacsim/_build/linux-x86_64/release/apps/isaacsim.exp.base.python.kit')


def write(name, value):
    path = OUT / name
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


async def check():
    try:
        import carb
        import numpy as np
        import omni.physx
        import omni.replicator.core as rep
        import omni.timeline
        import omni.usd
        from isaacsim.core.experimental.prims import Articulation
        from isaacsim.core.simulation_manager import SimulationManager as SM
        from PIL import Image
        from pxr import PhysxSchema, Usd, UsdGeom, UsdLux
        frozen = ROOT / 'depth_method/releases/rgbd-v2final/source'
        sys.path[:0] = [str(frozen / 'depth_method'), str(frozen / 'our_method')]
        from femto_dev.stage2_nav3d import load_nav3d
        config = load_nav3d(frozen / 'depth_method/config/femto_depth_v2_staged_recovery_v18.json')
        suite = json.loads(CASES.read_text())
        cases = suite['cases']
        assert len(cases) == 20 and len({c['id'] for c in cases}) == 20
        assert Path(suite['scene']).resolve() == (MAP/'navigation.usda').resolve()
        timeline = omni.timeline.get_timeline_interface()
        timeline.stop()
        timeline.set_auto_update(False)
        ok, error = await omni.usd.get_context().open_stage_async(str(MAP / 'navigation.usda'))
        if not ok:
            raise RuntimeError(str(error))
        stage = omni.usd.get_context().get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        assert not stage.GetCompositionErrors()
        assert stage.GetEndTimeCode() > stage.GetStartTimeCode()
        scene_sha = hashlib.sha256((MAP/'navigation.usda').read_bytes()).hexdigest()
        lights = [p for p in stage.Traverse() if p.HasAPI(UsdLux.LightAPI)]
        assert len(lights) == 17 and all(p.GetAttribute('inputs:exposure').Get() == 6 for p in lights)
        PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath('/World/PhysicsScene')).CreateTimeStepsPerSecondAttr(120)
        for _ in range(30):
            await omni.kit.app.get_app().next_update_async()
        rep.orchestrator.set_capture_on_play(False)
        SM.setup_simulation(dt=1/120, device='cpu')
        SM.enable_fabric(True)
        timeline.play()
        timeline.commit()
        await omni.kit.app.get_app().next_update_async()
        robot = Articulation('/World/L1Air/DemoPhysics')
        SM.initialize_physics()
        dofs = robot.get_dof_indices(['LeftWheelJoint', 'RightWheelJoint'])
        assert len(robot.dof_names) == 2
        query = omni.physx.get_physx_scene_query_interface()
        def obstacle(path):
            return path.startswith('/World/Workstations/') or (path.startswith('/World/Room/') and path != '/World/Room/Floor')
        product = rep.create.render_product('/World/L1Air/DemoPhysics/Base/FemtoBoltMount/RGB', (1280,720))
        dp = rep.create.render_product('/World/L1Air/DemoPhysics/Base/FemtoBoltMount/Depth', (512,512))
        rgb = rep.AnnotatorRegistry.get_annotator('rgb')
        depth = rep.AnnotatorRegistry.get_annotator('distance_to_image_plane')
        rgb.attach(product)
        depth.attach(dp)
        for _ in range(4):
            await rep.orchestrator.step_async(delta_time=0., rt_subframes=2, pause_timeline=False)
        settings = carb.settings.get_settings()
        for k,v in [('/rtx/rendermode','RealTimePathTracing'),('/rtx/post/aa/op',3),
                    ('/rtx/post/tonemap/op',4),('/rtx/post/tonemap/filmIso',200),
                    ('/rtx/post/tonemap/exposureTime',.02),('/rtx/post/tonemap/fNumber',5.),
                    ('/rtx/post/histogram/enabled',False)]:
            settings.set(k,v)
        floor_bound = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default','render','proxy']).ComputeWorldBound(
            stage.GetPrimAtPath('/World/Room/Floor')).ComputeAlignedBox()
        flo, fhi = np.array(floor_bound.GetMin()), np.array(floor_bound.GetMax())
        rows = []
        for case in cases:
            write('progress.json', dict(case=case['id'], completed=len(rows), total=20))
            xy, yaw = case['start_xy'], case['start_yaw']
            hits = set()
            def on_hit(hit):
                if obstacle(str(hit.collision)):
                    hits.add(str(hit.collision))
                return True
            for angle in np.linspace(0, 2*math.pi, 181):
                cs, sn = math.cos(angle), math.sin(angle)
                for box in config['robot']['collision_boxes_base']:
                    center, half = np.array(box['center']), np.array(box['size'])/2
                    # Preserve native scorer's independent 20mm body bottom.
                    top = center[2] + half[2]
                    if box is config['robot']['collision_boxes_base'][0]:
                        center[2], half[2] = (top+.02)/2, (top-.02)/2
                    x = xy[0]+center[0]*cs-center[1]*sn
                    y = xy[1]+center[0]*sn+center[1]*cs
                    query.overlap_box(carb.Float3(float(half[0]+.065),float(half[1]+.065),float(half[2])),
                        carb.Float3(x,y,float(center[2])),carb.Float4(0,0,math.sin(angle/2),math.cos(angle/2)),on_hit,False)
            for dx in np.arange(-.475,.5,.05):
                for dy in np.arange(-.475,.5,.05):
                    if max(abs(dx)-.025,0)**2 + max(abs(dy)-.025,0)**2 > .5**2:
                        continue
                    query.overlap_box(carb.Float3(.025,.025,(1.15-.02)/2),
                        carb.Float3(float(xy[0]+dx),float(xy[1]+dy),(1.15+.02)/2),
                        carb.Float4(0,0,0,1),on_hit,False)
            support = bool((np.array(xy)-.5 >= flo[:2]).all() and (np.array(xy)+.5 <= fhi[:2]).all() and abs(fhi[2]) < .001)
            assert not hits and support, (case['id'], hits, support)
            robot.set_world_poses(positions=[[*xy,0]],orientations=[[math.cos(yaw/2),0,0,math.sin(yaw/2)]])
            robot.set_velocities(linear_velocities=[[0,0,0]],angular_velocities=[[0,0,0]])
            robot.set_dof_positions([[0,0]],dof_indices=dofs)
            robot.set_dof_velocities([[0,0]],dof_indices=dofs)
            robot.set_dof_velocity_targets([[0,0]],dof_indices=dofs)
            for _ in range(120):
                SM.step(update_fabric=True)
            for _ in range(8):
                await rep.orchestrator.step_async(delta_time=0.,rt_subframes=2,pause_timeline=False)
            color = np.asarray(rgb.get_data())[...,:3].copy()
            distance = np.asarray(depth.get_data()).squeeze().copy()
            assert color.shape == (720,1280,3) and distance.shape == (512,512)
            Image.fromarray(color).save(OUT / (case['id']+'.jpg'), quality=88)
            np.savez_compressed(OUT / (case['id']+'_rgbd.npz'), rgb=color, depth_m=distance)
            valid_depth = np.isfinite(distance)&(distance>=.25)&(distance<=2.88)
            assert valid_depth.any(), 'No usable measured depth: '+case['id']
            import cv2
            corners = cv2.goodFeaturesToTrack(cv2.cvtColor(color,cv2.COLOR_RGB2GRAY),
                maxCorners=1000,qualityLevel=.01,minDistance=8)
            position, _ = robot.get_world_poses()
            position = position.numpy()[0]
            assert np.linalg.norm(position[:2]-xy) < .02 and abs(position[2]) < .03
            rows.append(dict(id=case['id'],passed=True,rotation_headings=181,
                environment_overlap_hits=sorted(hits),support_verified=support,
                settled_position_m=position.tolist(),start_xy_error_m=float(np.linalg.norm(position[:2]-xy)),
                rgb_mean_255=float(color.mean()),finite_depth_fraction=float(np.isfinite(distance).mean()),
                depth_in_femto_range_fraction=float(valid_depth.mean()),
                rgb_corner_count_diagnostic_only=0 if corners is None else len(corners),
                rgbd_capture_is_tracking_acceptance=False))
            write('partial_results.json', rows)
        write('native_preflight.json',dict(passed=True,case_count=20,cases=rows,
            scene_sha256=scene_sha,
            cases_sha256=hashlib.sha256(CASES.read_bytes()).hexdigest(),
            cases_path=str(CASES),suite_revision=suite['revision'],gpu=GPU,
            scope='Setup-only static poses and conservative overlap queries; no wheel-driven scan or navigation',
            continuous_region_USD_proof=str(CASES.parent/'geometry_preflight.json'),native_sampling_headings=181,
            lighting=dict(light_count=17,exposure_ev=6,iso=200,f_number=5,exposure_time_s=.02,aa=3,auto_exposure=False),
            semantic_model_calls=0,navigation_runs=0,wheel_velocity_targets_zero=True,
            transfer_teleportation_not_performed=True))
    except Exception:
        write('failure.json',dict(error=traceback.format_exc()))
        print(traceback.format_exc(),flush=True)


asyncio.ensure_future(check())
while app.is_running() and not (OUT/'native_preflight.json').exists() and not (OUT/'failure.json').exists():
    app.update()
app.close(wait_for_replicator=True,exit_code=1 if (OUT/'failure.json').exists() else 0)
