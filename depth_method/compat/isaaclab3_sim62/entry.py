"""Isaac Lab 3 launcher for the unchanged V17 policy and explicit Sim 6.2 adapter."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time


def write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def validate_job(job,candidate=None):
    """Keep the frozen all-checks gate at the explicit new-runtime entrance."""
    policy_root = Path(job['policy_root']).resolve()
    evaluation = policy_root.parent.parent
    manifest = json.loads((evaluation/'frozen_source_sha256.json').read_text())
    gate = json.loads((evaluation/'engineering/frozen_policy_gate.json').read_text())
    expected_count=2284;expected_files=485;revision='rgbd-v4-target-centered-dev-v17'
    profile='femto_depth_v4_target_centered_v17.json'
    if candidate is not None:
        release,hashes=candidate.verify()
        candidate.verify_gate(evaluation/'engineering/frozen_policy_gate.json')
        if hashes!=manifest:raise ValueError('Prepared source differs from explicit candidate')
        expected_count=len(json.loads((candidate.RELEASE/'expected_test_cases.json').read_text()))
        expected_files=len(hashes);revision=release['selected_version'];profile=Path(candidate.PROFILE).name
    if not (gate['all_checks_passed'] and gate['all_tests_executed'] and gate['passed']==gate['total']==expected_count
            and gate['source_sha256']==manifest and len(manifest)==expected_files):
        raise ValueError('Matching complete frozen 2284-check policy gate required')
    for relative, expected in manifest.items():
        if hashlib.sha256((policy_root.parent/relative).read_bytes()).hexdigest()!=expected:
            raise ValueError('Frozen policy source mismatch: '+relative)
    original=json.loads((evaluation/'cases20_original.json').read_text())
    prepared=json.loads(Path(job['cases']).read_text())
    selected=next(case for case in prepared['cases'] if case['id']==job['case_id'])
    registered=next(case for case in original['cases'] if case['id']==job['case_id'])
    if selected!=registered or prepared['revision']!=original['revision']:
        raise ValueError('Registered case condition changed')
    if job['duration_s']!=(240. if selected.get('warmup_category') else 120.) or job['speed_rad_s']!=.6:
        raise ValueError('Frozen navigation budget or startup speed changed')
    if (job.get('goal_profile')!=revision or job.get('nav3d_config_file')!=profile
            or job.get('nav3d_config_sha256')!=manifest.get('depth_method/config/'+profile)):
        raise ValueError('Exact frozen V17 navigation profile required')
    if job.get('restore_session') is not None or not job['semantic_detector']:
        raise ValueError('Fresh current-RGB semantic execution required')
    if job['renderer'] not in {'isaacsim_rtx','newton_warp','ovrtx'} or job['physics_backend']!='isaacsim_physx':
        raise ValueError('Unregistered renderer or physics backend')
    scene=json.loads((evaluation/'scene_adaptation.json').read_text())
    if not scene['passed'] or Path(job['scene']).resolve()!=(evaluation/'scene_input.usda').resolve():
        raise ValueError('Resolved original scene wrapper required')
    workspace=Path(job['workspace'])
    protected=json.loads((evaluation/'protected_before.json').read_text())
    for relative, expected in protected.items():
        if hashlib.sha256((workspace/relative).read_bytes()).hexdigest()!=expected:
            raise ValueError('Protected release, map or task changed: '+relative)
    return dict(passed=True,frozen_policy_files=len(manifest),original_engineering_checks=expected_count,
                original_gate_reused=candidate is None,policy_revision=revision,
                case=job['case_id'],scene_source_parameters_changed=False)


def adapted_source(source, preflight):
    # Explicitly versioned changes are confined to simulation/recording integration.
    old = "import builtins\nif not getattr(builtins,'_femto_native_startup_started',False):"
    if source.count(old) != 1:
        raise ValueError("Frozen runner bootstrap changed")
    source = source[:source.index(old)]
    source = source.replace("finally:app.post_quit()", "finally:pass")
    source = source.replace("    import omni.replicator.core as rep", "    # Rendering belongs to the separate Lab3 camera process")
    source = source.replace("        rep.orchestrator.set_capture_on_play(False)", "        pass")
    # Preserve Fabric physics. Separate render-camera prims explicitly receive
    # the physical articulation pose and the original fixed camera extrinsics.
    camera_marker="        product=rep.create.render_product(base+'/FemtoBoltMount/RGB',(1280,720))"
    camera_setup='''        render_camera_paths={};camera_mounts={};camera_ops={}
        camera_cache=UsdGeom.XformCache()
        for label in ('RGB','Depth'):
            original_camera=stage.GetPrimAtPath(base+'/FemtoBoltMount/'+label)
            relative,_=camera_cache.ComputeRelativeTransform(original_camera,stage.GetPrimAtPath(robot_root))
            camera_mounts[label]=relative
            new_path='/World/Sim62RenderCameras/'+label
            new_camera=UsdGeom.Camera.Define(stage,new_path).GetPrim()
            for attr in original_camera.GetAttributes():
                if attr.GetName().startswith('xformOp'):continue
                value=attr.Get()
                if value is not None:new_camera.CreateAttribute(attr.GetName(),attr.GetTypeName(),attr.IsCustom()).Set(value)
            render_camera_paths[label]=new_path
            camera_ops[label]=UsdGeom.Xformable(new_camera).AddTransformOp()
        def sync_render_cameras():
            position,quaternion=robot.get_world_poses()
            if hasattr(position,'numpy'):position=position.numpy();quaternion=quaternion.numpy()
            position=np.asarray(position)[0];quaternion=np.asarray(quaternion)[0]
            world=Gf.Matrix4d(1.)
            world.SetRotate(Gf.Quatd(float(quaternion[0]),Gf.Vec3d(*[float(x) for x in quaternion[1:]])))
            world.SetTranslateOnly(Gf.Vec3d(*[float(x) for x in position]))
            for label in ('RGB','Depth'):camera_ops[label].Set(camera_mounts[label]*world)
        sync_render_cameras()
'''
    if source.count(camera_marker)!=1:raise ValueError('Camera setup boundary changed')
    source=source.replace(camera_marker,camera_setup+camera_marker)
    source=source.replace("rep.create.render_product(base+'/FemtoBoltMount/RGB'", "rep.create.render_product(render_camera_paths['RGB']")
    source=source.replace("rep.create.render_product(base+'/FemtoBoltMount/Depth'", "rep.create.render_product(render_camera_paths['Depth']")
    render_start = source.index("        product=rep.create.render_product(render_camera_paths['RGB']")
    render_end = source.index("        await render();await render()", render_start)
    bridge = Path(__file__).with_name('sensor_bridge.txt').read_text()
    source = source[:render_start] + bridge + source[render_end:]
    source = source.replace("finally:pass", "finally:\n        if 'render_service' in locals() and not job.get('shared_renderer'):\n            (render_folder/'STOP').touch()\n            render_service.wait(timeout=30)")
    source = source.replace("        if True:\n            # This camera is created after navigation", "        if False:\n            # This camera is created after navigation")
    marker = "        policy=FemtoPolicy(config,case.get('warmup_category')"
    if source.count(marker) != 1:
        raise ValueError("Frozen setup boundary changed")
    injection = '''        # Sim 6.2 integration evidence: evaluated scene state never enters the policy.
        from pxr import UsdGeom
        def capture_evaluation_metadata(stamp, sequence):
            sync_render_cameras()
            cache=UsdGeom.XformCache()
            cameras={}
            for label in ('RGB','Depth'):
                camera_prim=stage.GetPrimAtPath(render_camera_paths[label])
                camera=UsdGeom.Camera(camera_prim)
                cameras[label]=dict(matrix=np.asarray(cache.GetLocalToWorldTransform(camera_prim)).tolist(),
                    focal_length=float(camera.GetFocalLengthAttr().Get()),
                    horizontal_aperture=float(camera.GetHorizontalApertureAttr().Get()),
                    vertical_aperture=float(camera.GetVerticalApertureAttr().Get()))
            return dict(time_s=float(stamp),sequence=int(sequence),cameras=cameras,bodies=sensor_request()['bodies'],policy_input=False)
        if job.get('preflight_only'):
            await render();await render()
            color=array(rgb.get_data())[...,:3].astype(np.uint8).copy()
            z=array(depth.get_data()).squeeze().astype(np.float32).copy()
            Image.fromarray(color).save(out/'preflight_rgb.png')
            np.save(out/'preflight_depth.npy',z)
            valid_depth=np.isfinite(z)&(z>=.25)&(z<=2.88)
            if color.shape!=(720,1280,3) or z.shape!=(512,512) or color.std()<2 or valid_depth.sum()<100:
                raise RuntimeError('Sim 6.2 native sensor preflight failed')
            sensor_rows=motion_sensors.consume() if motion_sensors is not None else ()
            probe=FemtoPolicy(config,case.get('warmup_category') or case['target'],None)
            probe_packet=probe.step_native(NativeFrame(color,z,0.,0.,0.,0,()),np.zeros(2))
            if hasattr(probe,'shutdown'):probe.shutdown()
            saved_position,saved_quaternion,saved_yaw,_,_=state()
            turned_yaw=saved_yaw+.20
            robot.set_world_poses(positions=[saved_position],orientations=[[math.cos(turned_yaw/2),0,0,math.sin(turned_yaw/2)]])
            robot.set_velocities(linear_velocities=[[0,0,0]],angular_velocities=[[0,0,0]])
            for _ in range(4):SM.step(update_fabric=True)
            await render()
            turned=array(rgb.get_data())[...,:3].astype(np.uint8).copy()
            camera_change=float(np.mean(abs(turned.astype(float)-color)))
            Image.fromarray(turned).save(out/'preflight_turned_rgb.png')
            if camera_change<2:raise RuntimeError('Camera image does not follow the simulated base pose')
            robot.set_world_poses(positions=[saved_position],orientations=[saved_quaternion])
            robot.set_velocities(linear_velocities=[[0,0,0]],angular_velocities=[[0,0,0]])
            write('native_preflight.json',dict(passed=True,rgb_shape=list(color.shape),depth_shape=list(z.shape),
                rgb_std=float(color.std()),valid_depth_pixels=int(valid_depth.sum()),
                physics_dt_s=SM.get_physics_dt(),raw_motion_samples=len(sensor_rows),
                camera_metadata=capture_evaluation_metadata(0,0),source_policy_modified=False,
                policy_class=type(probe).__name__,first_decision_status=probe_packet['status'],
                camera_follow_test_yaw_rad=.20,camera_follow_mean_absolute_pixel_change=camera_change,
                camera_follow_verified=True,fabric_enabled=SM.is_fabric_enabled(),
                navigation_runs=0,nonzero_wheel_commands=0,model_calls=0))
            write('progress.json',dict(status='preflight_complete'))
            return
        render_timings=[]
        camera_log=(out/'camera_states_eval_only.jsonl').open('w')
'''
    source = source.replace(marker, injection + marker)
    source = source.replace("                    await render();color=array(rgb.get_data())", "                    render_began=time.perf_counter()\n                    await render();render_timings.append(time.perf_counter()-render_began)\n                    camera_log.write(json.dumps(capture_evaluation_metadata(t,frames))+'\\n');camera_log.flush()\n                    color=array(rgb.get_data())")
    source = source.replace("        if motion_log is not None:motion_log.close()", "        camera_log.close()\n        write('render_timings.json',dict(seconds=render_timings,scope='camera render including subframes; same process CPU wall time'))\n        if motion_log is not None:motion_log.close()")
    return source


def main(job_validator=validate_job):
    clean_environment=dict(os.environ)
    from isaaclab.app import add_launcher_args, launch_simulation
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    add_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    args.enable_cameras = False
    output = args.output.resolve()
    if any((output/name).exists() for name in ('result.json','failure.json','decisions.jsonl',
                                               'launcher_completion.json','admission_receipt.json')):
        raise ValueError('This output already contains an execution attempt; prepare a new output directory')
    job = json.loads((output / "run_config.json").read_text())
    write(output/'admission_receipt.json',job_validator(job))
    os.environ["FEMTO_STARTUP_OUTPUT"] = str(output)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    root = Path(job["policy_root"])
    sys.path[:0] = [str(root), str(root.parent / "our_method")]
    original = root / "scripts/run_femto_nav3d_native.py"
    content = original.read_text()
    adapted = adapted_source(content, job.get("preflight_only", False))
    (output / "adapted_native_runner.py").write_text(adapted)
    write(output / "compatibility_source.json", dict(
        original_runner=str(original), original_sha256=hashlib.sha256(content.encode()).hexdigest(),
        adapted_sha256=hashlib.sha256(adapted.encode()).hexdigest(),
        adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope="Lab3 render-only sensor bridge, launcher and evaluation metadata; Sim6.2 PhysX authority unchanged",
        policy_classes_modified=False))
    import isaaclab.sim as sim_utils
    from isaaclab_physx.physics import PhysxCfg
    assert importlib.metadata.version("isaacsim") == "6.2.0.0"
    cfg = sim_utils.SimulationCfg(dt=1/120, device="cpu" if job.get("shared_renderer") else "cuda:0", physics=PhysxCfg())
    with launch_simulation(cfg, args):
        import omni.kit.app
        app = omni.kit.app.get_app()
        manager = app.get_extension_manager()
        for extension in ("isaacsim.core.experimental.prims", "isaacsim.core.simulation_manager",
                          "isaacsim.sensors.experimental.physics"):
            if not manager.set_extension_enabled_immediate(extension, True):
                if not manager.is_extension_enabled(extension):
                    raise RuntimeError("Required Sim 6.2 extension unavailable: " + extension)
        namespace = {"__name__": "sim62_native_adapter", "__file__": str(original), "SIM62_CLEAN_ENV": clean_environment}
        exec(compile(adapted, str(output / "adapted_native_runner.py"), "exec"), namespace)
        task = asyncio.ensure_future(namespace["run"]())
        started = time.monotonic()
        while not task.done() and app.is_running():
            app.update()
            time.sleep(.01)
        if task.done():
            task.result()
        write(output / "launcher_completion.json", dict(wall_s=time.monotonic()-started, task_done=task.done()))
        if (output / "failure.json").exists():
            raise RuntimeError((output / "failure.json").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-output", type=Path)
    args, _ = parser.parse_known_args()
    output = args.output or args.check_output
    if output is not None:
        job = json.loads((output / "run_config.json").read_text())
        plan = Path(job["policy_root"]).resolve().parent.parent / "experiment_plan.json"
        if plan.is_file() and json.loads(plan.read_text()).get("selected_version") == "rgbd-v4final":
            final = Path(__file__).resolve().parents[2] / "scripts/run_v4final_sim62.py"
            os.execv(sys.executable, [sys.executable, str(final), *sys.argv[1:]])
    main()
