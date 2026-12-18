"""Qwen27B fixed-start agent integration, derived from the preserved VLM runtime.

Derived from check_motion_runtime.py; original scene/physics/contact checks remain.
Motion authority is the explicit fixed setup diagnostic, not calibrated depth.
This is not a full arrival/retreat task or continuous-time navigation.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np
from isaaclab.app import add_launcher_args, launch_simulation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "vlm_memory_lab/src"))
from vlm_memory_lab.control.segment_contract import MotionRequest, ObservationKey, SegmentContract
from vlm_memory_lab.control.motion_gate import LatchedMotionGate, MotionLease

ROBOT = "/World/L1Air/DemoPhysics"
DT = 1 / 120


def yaw(q):
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_launcher_args(parser)
    parser.add_argument("--asset-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--solver-profile", choices=["authored", "tgs36p4v"], default="authored")
    parser.add_argument("--native-cylinder", action="store_true", help="Diagnostic analytic cylinder collision candidate")
    parser.add_argument("--physics-device", choices=["cuda:0", "cpu"], default="cuda:0")
    parser.add_argument("--solver-type", choices=["TGS", "PGS"], default="TGS")
    parser.add_argument("--setup-pose-json", type=Path, help="Separate setup-only probe, never a policy input")
    parser.add_argument("--gate-fault-probe", action="store_true", help="Additional fixed-setup diagnostic: fault latching and actual zero writes")
    parser.add_argument("--probe-protocol-json", type=Path, help="Explicit bounded observation-capture variant; never a navigation policy")
    parser.add_argument("--queue-dir",type=Path,required=True)
    parser.add_argument("--target-report",type=Path,default=None,help="Unused legacy compatibility argument; Qwen requires live RGB identity")
    args = parser.parse_args()
    if args.gate_fault_probe or args.probe_protocol_json:raise ValueError("incompatible_protocol_variant")
    args.headless = True
    args.enable_cameras = True
    setup_case = json.loads(args.setup_pose_json.read_text()) if args.setup_pose_json else None
    out = args.output_dir.resolve()
    if out.exists():
        raise RuntimeError("Every attempt requires a new output directory")
    manifest = json.loads(args.asset_manifest.read_text())
    if not manifest["all_checks_passed"]:
        raise RuntimeError("Asset adaptation has not passed")
    out.mkdir(parents=True)
    for source in [Path(__file__), ROOT / "vlm_memory_lab/src/vlm_memory_lab/control/segment_contract.py"]:
        shutil.copy2(source, out / source.name)
    if args.gate_fault_probe:
        for source in [ROOT/"vlm_memory_lab/src/vlm_memory_lab/control/motion_gate.py",
                       ROOT/"vlm_memory_lab/src/vlm_memory_lab/geometry/free_volume.py",
                       ROOT/"vlm_memory_lab/src/vlm_memory_lab/geometry/swept_body.py",
                       ROOT/"vlm_memory_lab/src/vlm_memory_lab/geometry/v17_pixel_volume.py",
                       ROOT/"vlm_memory_lab/src/vlm_memory_lab/geometry/V17_VOLUME_PROVENANCE.json"]:
            shutil.copy2(source,out/source.name)
    protocol = {
        "revision": "fixed_start_motion_probe_v2", "case_id": setup_case["id"] if setup_case else "kitchen20_12",
        "separate_setup_pose_source": str(args.setup_pose_json) if args.setup_pose_json else None,
        "camera_schedule": "integer_12_step_batch_capture_single_0p1s_camera_update",
        "gate_fault_probe": args.gate_fault_probe,
        "gate_fault_fixture": "privileged fixed setup only; not a depth-derived motion authorization",
        "gate_faults_predeclared": ["tracking_invalid","motion_lease_expired_or_noncausal","lease_anchor_mismatch"] if args.gate_fault_probe else [],
        "solver_profile": args.solver_profile,
        "native_cylinder_collision": args.native_cylinder,
        "physics_device": args.physics_device,
        "solver_type": args.solver_type,
        "dt_s": DT, "translation_speed_m_s": 0.03, "rotation_speed_rad_s": 0.1,
        "linear_acceleration_m_s2": 0.15, "angular_acceleration_rad_s2": 0.5,
        "fixed_start_disk_radius_m": 0.5, "z_range_m": [0.02, 1.15],
        "full_turn_padded_radius_m": 0.4668846217214699,
        "maximum_center_displacement_m": 0.028, "reserved_braking_distance_m": 0.004,
        "stop_hold_s": 0.5, "stop_timeout_s": 1.5,
        "steps": [
            {"name": "forward_checkpoint", "skill": "translate", "amount": 0.5,
             "checkpoint_encoder_m": 0.012},
            {"name": "reverse", "skill": "translate", "amount": -0.015},
            {"name": "left", "skill": "rotate", "amount": math.radians(3)},
            {"name": "right", "skill": "rotate", "amount": -math.radians(3)},
            {"name": "forward_cancel", "skill": "translate", "amount": 0.05,
             "cancel_after_s": 0.25},
            {"name": "reverse_after_cancel", "skill": "translate", "amount": -0.008},
        ],
        "checks_predeclared": {
            "linear_encoder_vs_gt_error_m": 0.004,
            "gyro_integral_vs_gt_error_rad": math.radians(0.4),
            "rotation_encoder_vs_gt_error_rad": math.radians(1),
            "stop_translation_m": 0.004, "stop_rotation_rad": math.radians(0.5),
            "minimum_signed_translation_m": 0.003,
            "minimum_signed_rotation_rad": math.radians(2),
            "idle_replay_displacement_m": 0.001,
        },
        "scope": "single fixed-start primitive experiment, not autonomous navigation",
        "privileged_data": "setup geometry; GT pose for evaluation and emergency containment only",
    }
    if args.probe_protocol_json:
        variant=json.loads(args.probe_protocol_json.read_text())
        checkpoint=variant.get("forward_checkpoint_encoder_m")
        if (not isinstance(checkpoint,(float,int)) or not math.isfinite(checkpoint) or not .012<=checkpoint<=.023 or
            variant.get("maximum_center_displacement_m")!=.028 or variant.get("fixed_disk_radius_m")!=.5 or
            variant.get("all_other_motion_and_stop_parameters_unchanged") is not True or
            variant.get("policy_world_pose_allowed") is not False):raise ValueError("invalid_bounded_capture_variant")
        protocol["revision"]="fixed_start_motion_probe_v3_explicit_capture_variant"
        protocol["steps"][0]["checkpoint_encoder_m"]=checkpoint
        protocol["capture_variant"]=variant
        protocol["capture_variant_sha256"]=hashlib.sha256(args.probe_protocol_json.read_bytes()).hexdigest()
        shutil.copy2(args.probe_protocol_json,out/"capture_variant.json")
    protocol["revision"]="qwen27b_fixed_start_agent_segments_v1"
    protocol["agent_model"]="qwen3.8-27b-fp8"
    protocol["target_identity"]="live unlabelled RGB first; then model-selected measured rim candidate"
    protocol["steps"]=[]
    protocol["scope"]="VLM-selected fixed-start centimetre segments; paused physics inference; not navigation acceptance"
    protocol["maximum_vlm_turns"]=3
    protocol["maximum_segment_s"]=.2
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    if args.setup_pose_json:
        shutil.copy2(args.setup_pose_json, out / "setup_pose_eval_only.json")
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "status": "initializing",
              "scope": protocol["scope"], "navigation_runs": 0, "model_calls": 0, "training_runs": 0,
              "physical_motion_experiments": 1, "checks": {}, "segments": [],
              "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "asset_manifest": str(args.asset_manifest.resolve()),
              "protocol_sha256": hashlib.sha256((out / "protocol.json").read_bytes()).hexdigest()}
    started = time.perf_counter()
    samples, contacts, captures = [], [], []

    def save():
        report["wall_seconds"] = time.perf_counter() - started
        (out / "runtime.json").write_text(json.dumps(report, indent=2) + "\n")
        (out / "motion_samples.json").write_text(json.dumps(samples, separators=(",", ":")) + "\n")
        (out / "contacts.json").write_text(json.dumps(contacts, indent=2) + "\n")

    save()
    try:
        import isaaclab.sim as sim_utils
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import ArticulationCfg, RigidObjectCfg
        from isaaclab.sensors import CameraCfg, ContactSensorCfg, ImuCfg, SensorBase
        from isaaclab.utils import instantiate
        from isaaclab_physx.physics import PhysxCfg
        from isaaclab_physx.renderers import IsaacRtxRendererCfg
        cfg = sim_utils.SimulationCfg(dt=DT, device=args.physics_device,
                                     physics=PhysxCfg(solver_type=1 if args.solver_type == "TGS" else 0,
                                         enable_external_forces_every_iteration=args.solver_type == "TGS"),
                                     physics_prim_path="/World/LabPhysicsScene", render_interval=12,
                                     enable_scene_query_support=True)
        report["external_forces_every_iteration"] = cfg.physics.enable_external_forces_every_iteration
        with launch_simulation(cfg, args):
            import carb
            import omni.physx
            import omni.usd
            from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Usd, UsdGeom, UsdPhysics
            stage = None
            robot = None
            try:
                omni.usd.get_context().open_stage(manifest["adapted_scene"])
                stage = omni.usd.get_context().get_stage()
                stage.SetEditTarget(stage.GetSessionLayer())
                cases = json.loads((ROOT / "classroom_scene/tasks/scanned_kitchen_blackboard_v2/cases20.json").read_text())
                case = setup_case if setup_case else next(c for c in cases["cases"] if c["id"] == protocol["case_id"])
                root = stage.GetPrimAtPath("/World/L1Air")
                root.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*case["start_xy"], 0))
                root.GetAttribute("xformOp:rotateZ").Set(math.degrees(case["start_yaw"]))
                for p in list(stage.Traverse()):
                    if p.IsA(UsdPhysics.Scene):
                        stage.OverridePrim(p.GetPath()).SetActive(False)
                for name in ["Base", "LeftWheel", "RightWheel"]:
                    PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(ROBOT + "/" + name)).CreateThresholdAttr(0.)
                art_api = PhysxSchema.PhysxArticulationAPI(stage.GetPrimAtPath(ROBOT))
                report["authored_solver_iterations"] = {
                    "position": art_api.GetSolverPositionIterationCountAttr().Get(),
                    "velocity": art_api.GetSolverVelocityIterationCountAttr().Get()}
                if args.solver_profile == "tgs36p4v":
                    # Explicit compatibility candidate in the session layer of this new project.
                    art_api.GetSolverPositionIterationCountAttr().Set(36)
                    art_api.GetSolverVelocityIterationCountAttr().Set(4)
                report["effective_solver_iterations"] = {
                    "position": art_api.GetSolverPositionIterationCountAttr().Get(),
                    "velocity": art_api.GetSolverVelocityIterationCountAttr().Get()}
                collision_bounds = []
                bound_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy])
                for p in Usd.PrimRange(stage.GetPrimAtPath(ROBOT)):
                    if p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get():
                        b = bound_cache.ComputeRelativeBound(p, stage.GetPrimAtPath(ROBOT)).ComputeAlignedBox()
                        a, z = np.asarray(b.GetMin()), np.asarray(b.GetMax())
                        padded_radius = math.hypot(max(abs(a[0]), abs(z[0]))+.065, max(abs(a[1]), abs(z[1]))+.065)
                        collision_bounds.append({"prim": str(p.GetPath()), "bounds_base_m": [a.tolist(), z.tolist()],
                                                 "padded_full_turn_radius_m": padded_radius})
                report["collision_bounds_from_current_usd"] = collision_bounds
                if max(b["padded_full_turn_radius_m"] for b in collision_bounds) > protocol["full_turn_padded_radius_m"]+1e-8:
                    raise RuntimeError("Current collision envelope exceeds fixed-disk experiment envelope")
                radii = [UsdGeom.Cylinder(stage.GetPrimAtPath(ROBOT + "/" + n)).GetRadiusAttr().Get()
                         for n in ["LeftWheel", "RightWheel"]]
                joint_origins = [UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(ROBOT + "/" + n)).GetLocalPos0Attr().Get()
                                 for n in ["LeftWheelJoint", "RightWheelJoint"]]
                radius = sum(radii) / 2
                track = abs(joint_origins[0][1] - joint_origins[1][1])
                axes = [UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(ROBOT + "/" + n)).GetAxisAttr().Get()
                        for n in ["LeftWheelJoint", "RightWheelJoint"]]
                report["wheel_geometry_from_usd"] = {"radii_m": radii, "track_m": track,
                                                       "joint_axes": axes, "units": "SI except USD angle attrs"}
                if axes != ["Y", "Y"] or not 0.06 < radius < 0.07 or not 0.32 < track < 0.33:
                    raise RuntimeError("Unexpected wheel geometry")
                sim = sim_utils.SimulationContext(cfg)
                if args.native_cylinder:
                    carb.settings.get_settings().set("/physics/collisionCylinderCustomGeometry", True)
                report["cylinder_custom_geometry_before_reset"] = carb.settings.get_settings().get("/physics/collisionCylinderCustomGeometry")
                robot = instantiate(ArticulationCfg(prim_path=ROBOT, spawn=None,
                    actuators={"wheels": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=None, damping=None)}))
                # Invisible noncolliding free-fall body provides an independent per-step
                # clock check via dv_z = -g*dt, including camera rendering/capture work.
                clock_probe = instantiate(RigidObjectCfg(prim_path="/World/LabClockProbe",
                    spawn=sim_utils.SphereCfg(radius=.005, visible=False,
                        rigid_props=sim_utils.RigidBodyPropertiesCfg(linear_damping=0., angular_damping=0.,
                            disable_gravity=False, max_linear_velocity=1000.),
                        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
                        mass_props=sim_utils.MassPropertiesCfg(mass=.001)),
                    init_state=RigidObjectCfg.InitialStateCfg(pos=(0., 0., 1000.))))
                imu = instantiate(ImuCfg(prim_path=ROBOT + "/Base", update_period=DT))
                contact_sensors = [instantiate(ContactSensorCfg(prim_path=ROBOT + "/" + n,
                    update_period=DT, filter_prim_paths_expr=["/World/Room/Floor"]))
                    for n in ["Base", "LeftWheel", "RightWheel"]]

                def camera(name, w, h, types):
                    path = ROBOT + "/Base/FemtoBoltMount/" + name
                    c = UsdGeom.Camera(stage.GetPrimAtPath(path))
                    descriptor = sim_utils.PinholeCameraCfg(focal_length=c.GetFocalLengthAttr().Get(),
                        horizontal_aperture=c.GetHorizontalApertureAttr().Get(),
                        vertical_aperture=c.GetVerticalApertureAttr().Get(),
                        clipping_range=tuple(c.GetClippingRangeAttr().Get()))
                    return instantiate(CameraCfg(prim_path=path, spawn=descriptor, width=w, height=h,
                        update_period=0., data_types=types, renderer_cfg=IsaacRtxRendererCfg()))
                rgb = camera("RGB", 640, 360, ["rgb"])
                depth = camera("Depth", 512, 512, ["distance_to_image_plane"])
                cache = UsdGeom.XformCache()
                base_inverse = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(ROBOT + "/Base")).GetInverse()
                report["camera_opengl_to_base_row_matrices"] = {
                    n: np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(ROBOT + "/Base/FemtoBoltMount/" + prim)) * base_inverse).tolist()
                    for n, prim in [("rgb", "RGB"), ("depth", "Depth")]}
                sim.reset()
                settings = carb.settings.get_settings()
                report["cylinder_custom_geometry_after_reset"] = settings.get("/physics/collisionCylinderCustomGeometry")
                for key, value in {"/rtx/rendermode": "RealTimePathTracing", "/rtx/post/tonemap/op": 4,
                    "/rtx/post/tonemap/filmIso": 200, "/rtx/post/tonemap/exposureTime": .02,
                    "/rtx/post/tonemap/fNumber": 5., "/rtx/post/histogram/enabled": False,
                    "/rtx/sdg/force/disableColorRender": False}.items():
                    settings.set(key, value)
                if robot.joint_names != ["LeftWheelJoint", "RightWheelJoint"]:
                    raise RuntimeError("Unexpected joint order")
                query = omni.physx.get_physx_scene_query_interface()
                ground = "/World/Room/Floor"
                def is_environment(path):
                    return path.startswith("/World/") and not path.startswith("/World/L1Air/") and path != ground
                def contact_callback(headers, data):
                    for h in headers:
                        paths = [str(PhysicsSchemaTools.intToSdfPath(h.actor0)),
                                 str(PhysicsSchemaTools.intToSdfPath(h.actor1))]
                        if any(p.startswith(ROBOT) for p in paths):
                            contacts.append({"step": len(samples), "actors": paths,
                                             "environment_collision": any(is_environment(p) for p in paths)})
                subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(contact_callback)
                physics_step_dts = []
                physics_subscription = omni.physx.get_physx_interface().subscribe_physics_step_events(
                    lambda dt: physics_step_dts.append(float(dt)))
                native_clock = getattr(omni.physx.get_physx_interface(), "get_simulation_time", None)
                report["native_clock_api_available"] = native_clock is not None
                gyro_bias = np.zeros(3)
                gyro_integral = 0.
                encoder_s, encoder_yaw = 0., 0.
                previous_joints = None
                tick = 0
                containment_origin = None
                current_v, current_w = 0., 0.
                previous_probe_vz = None
                gate = LatchedMotionGate(allow_fixed_setup_diagnostic=True)
                observer = None
                gate_context = None

                def step(label, v=0., w=0., abrupt_stop=False):
                    nonlocal tick, previous_joints, encoder_s, encoder_yaw, gyro_integral, current_v, current_w, previous_probe_vz
                    gate_event = None
                    if gate_context is not None:
                        v,w,gate_event=gate.filter(gate_context["request_id"],v,w,tick*DT,
                            anchor_id=gate_context["anchor_id"],tracking_valid=gate_context["tracking_valid"],
                            lease=gate_context["lease"])
                        abrupt_stop = abrupt_stop or not gate_event["allowed"]
                    # Stop commands take effect immediately; acceleration ramps apply only to motion starts.
                    if abrupt_stop:
                        current_v, current_w = 0., 0.
                    else:
                        current_v += float(np.clip(v-current_v, -.15*DT, .15*DT))
                        current_w += float(np.clip(w-current_w, -.5*DT, .5*DT))
                    targets = [(current_v-current_w*track/2)/radius, (current_v+current_w*track/2)/radius]
                    robot.actuators.target_command.velocity.torch[0, :] = robot.actuators.target_command.velocity.torch.new_tensor(targets)
                    robot.write_data_to_sim()
                    native_time_before = native_clock() if native_clock else None
                    sim.step(render=((tick+1) % 12 == 0))
                    native_time_after = native_clock() if native_clock else None
                    robot.update(DT)
                    clock_probe.update(DT)
                    probe_vz = float(clock_probe.data.root_vel_w.torch[0, 2].item())
                    inferred_dt = (previous_probe_vz-probe_vz)/9.81 if previous_probe_vz is not None else None
                    previous_probe_vz = probe_vz
                    imu.update(DT)
                    if (tick+1) % 12 == 0:
                        # One camera clock update per requested exposure; avoid
                        # accumulating a float32 camera clock at the 120 Hz motor cadence.
                        SensorBase.update_batch([rgb, depth], 12*DT)
                    force_rows = []
                    for sensor in contact_sensors:
                        sensor.update(DT)
                        force_rows.append({"net_force_w_eval_only_N": sensor.data.net_forces_w.torch.cpu().reshape(-1, 3).tolist(),
                            "floor_force_w_eval_only_N": sensor.data.force_matrix_w.torch.cpu().reshape(-1, 3).tolist()})
                    joints = robot.data.joint_pos.torch[0].cpu().numpy().copy()
                    joint_vel = robot.data.joint_vel.torch[0].cpu().numpy().copy()
                    gyro = imu.data.ang_vel_b.torch[0].cpu().numpy().copy()
                    acc = imu.data.lin_acc_b.torch[0].cpu().numpy().copy()
                    if previous_joints is not None:
                        delta = joints-previous_joints
                        encoder_s += float(radius * delta.sum()/2)
                        encoder_yaw += float(radius * (delta[1]-delta[0])/track)
                    previous_joints = joints
                    gyro_integral += float((gyro[2]-gyro_bias[2])*DT)
                    tick += 1
                    row = {"step": tick, "time_s": tick*DT, "phase": label,
                           "motion_gate": gate_event,
                           "native_physics_time_before_s": native_time_before,
                           "native_physics_time_after_s": native_time_after,
                           "clock_probe_velocity_z_eval_only_m_s": probe_vz,
                           "clock_probe_inferred_dt_eval_only_s": inferred_dt,
                           "wheel_targets_rad_s": targets, "joint_pos_rad": joints.tolist(),
                           "joint_vel_rad_s": joint_vel.tolist(), "imu_gyro_body_rad_s": gyro.tolist(),
                           "imu_acc_body_m_s2": acc.tolist(), "encoder_s_m": encoder_s,
                           "encoder_yaw_rad": encoder_yaw, "gyro_yaw_rad": gyro_integral,
                           "contacts_tensor_eval_only": force_rows,
                           "root_velocity_eval_only": robot.data.root_vel_w.torch[0].cpu().tolist(),
                           "root_pos_w_eval_only": robot.data.root_pos_w.torch[0].cpu().tolist(),
                           "root_quat_xyzw_eval_only": robot.data.root_quat_w.torch[0].cpu().tolist()}
                    samples.append(row)
                    if tick % 12 == 0:
                        color = rgb.data.output["rgb"].torch[0].cpu().numpy()[..., :3].copy()
                        z = depth.data.output["distance_to_image_plane"].torch[0].cpu().numpy()[..., 0].copy()
                        captures.append({"step": tick, "time_s": tick*DT, "phase": label,
                            "rgb_frame": rgb.frame.torch.tolist(), "depth_frame": depth.frame.torch.tolist(),
                            "rgb_sensor_timestamp_s": rgb._timestamp_last_update.numpy().tolist(),
                            "depth_sensor_timestamp_s": depth._timestamp_last_update.numpy().tolist(),
                            "rgb_std": float(color.std()), "valid_depth_fraction": float((np.isfinite(z)&(z>=.25)&(z<=2.88)).mean())})
                        np.savez_compressed(out / f"rgbd_{tick:05d}.npz", rgb=color, depth_optical_z_m=z,
                            rgb_K=rgb.data.intrinsic_matrices.torch[0].cpu().numpy(),
                            depth_K=depth.data.intrinsic_matrices.torch[0].cpu().numpy())
                    if observer is not None:
                        observer.sensor(row,captures[-1] if tick % 12 == 0 else None)
                    if containment_origin is not None:
                        displacement = np.linalg.norm(np.array(row["root_pos_w_eval_only"])[:2]-containment_origin)
                        if displacement > protocol["maximum_center_displacement_m"]:
                            raise RuntimeError("Privileged fixed-disk containment guard: displacement limit")
                    if any(c["environment_collision"] for c in contacts):
                        raise RuntimeError("Environment contact: stopping diagnostic")
                    return row

                for _ in range(120):
                    step("settle", abrupt_stop=True)
                # Certification is repeated on the actual loaded PhysX scene, before nonzero targets.
                hits, query_count = set(), 0
                positive_hits = []
                def positive_callback(hit):
                    positive_hits.append(str(hit.collision))
                    return True
                query.overlap_box(carb.Float3(.02, .02, .02),
                    carb.Float3(case["start_xy"][0], case["start_xy"][1], -.05),
                    carb.Float4(0, 0, 0, 1), positive_callback, False)
                def hit_callback(hit):
                    path = str(hit.collision)
                    if is_environment(path):
                        hits.add(path)
                    return True
                cell = .05
                for dx in np.arange(-.5+cell/2, .5, cell):
                    for dy in np.arange(-.5+cell/2, .5, cell):
                        if max(abs(dx)-cell/2, 0)**2 + max(abs(dy)-cell/2, 0)**2 > .5**2:
                            continue
                        query.overlap_box(carb.Float3(cell/2, cell/2, (1.15-.02)/2),
                            carb.Float3(case["start_xy"][0]+float(dx), case["start_xy"][1]+float(dy), (1.15+.02)/2),
                            carb.Float4(0, 0, 0, 1), hit_callback, False)
                        query_count += 1
                floor = stage.GetPrimAtPath(ground)
                box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(floor).ComputeAlignedBox()
                lo, hi = np.asarray(box.GetMin()), np.asarray(box.GetMax())
                matrix = np.asarray(UsdGeom.Xformable(floor).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
                support = bool(floor.IsA(UsdGeom.Cube) and np.max(abs(matrix[:3,:3]-np.diag(np.diag(matrix[:3,:3]))))<1e-9
                    and (np.array(case["start_xy"])-.5 >= lo[:2]).all()
                    and (np.array(case["start_xy"])+.5 <= hi[:2]).all() and abs(hi[2])<.001)
                report["fixed_setup_certificate_eval_only"] = {"query_count": query_count, "hits": sorted(hits),
                    "positive_control_floor_hits": sorted(set(positive_hits)),
                    "support_verified": support, "radius_m": .5, "z_range_m": [.02, 1.15],
                    "fixed_at_original_start": True, "supplied_to_policy": False}
                if hits or not support or ground not in positive_hits:
                    raise RuntimeError("Fixed start setup certificate failed")
                gyro_bias = np.mean([s["imu_gyro_body_rad_s"] for s in samples[-60:]], axis=0)
                report["stationary_calibration"] = {"gyro_bias_body_rad_s": gyro_bias.tolist(),
                    "mean_acc_body_m_s2": np.mean([s["imu_acc_body_m_s2"] for s in samples[-60:]], axis=0).tolist(),
                    "samples": 60, "duration_s": .5}
                containment_origin = np.array(case["start_xy"])
                report["status"] = "stepping_motion"
                save()
                contract = SegmentContract()
                observation_id = 0

                def stop_and_hold(label):
                    consecutive = 0
                    for _ in range(round(protocol["stop_timeout_s"]/DT)):
                        row = step(label, abrupt_stop=True)
                        stopped = max(abs(x) for x in row["joint_vel_rad_s"]) < .02 and abs(row["imu_gyro_body_rad_s"][2]-gyro_bias[2]) < .01
                        consecutive = consecutive+1 if stopped else 0
                        if consecutive >= round(protocol["stop_hold_s"]/DT):
                            return row
                    raise RuntimeError("Encoder/IMU stop settling timeout")

                from qwen_agent_controller import QwenAgentController as DecisionProbeController
                from dataclasses import replace
                observer=DecisionProbeController(report,out,args.queue_dir,args.target_report)
                observer.sensor(samples[-1],captures[-1])
                for _ in range(12):step("qualified_initial_depth",abrupt_stop=True)
                contract=SegmentContract(maximum_duration_s=.2)
                ground_step=tick
                report["current_view_grounding"]=observer.ground_current_view()
                report["current_view_grounding"]["pause_steps"]=tick-ground_step
                report["model_calls"]+=report["current_view_grounding"]["model_calls"]
                for _ in range(12):step("current_semantic_region_measurement",abrupt_stop=True)
                report["decision_probe"]={"clock_mode":"functional_paused_physics_while_stopped",
                    "motion_authority":"privileged_fixed_setup_diagnostic; nominal depth budgets remain uncalibrated",
                    "general_motor_permission":False,"turns":[],"model_calls":0}
                for turn in range(protocol["maximum_vlm_turns"]):
                    stop_and_hold("decision_stop")
                    while tick % 12:step("align_decision_capture",abrupt_stop=True)
                    key,context=observer.context(turn)
                    source_frame=dict(observer.frame)
                    pause_before=tick
                    pause_targets=list(samples[-1]["wheel_targets_rad_s"])
                    value,item=observer.proposal(key,context,turn)
                    report["model_calls"]+=1
                    report["decision_probe"]["model_calls"]+=1
                    item["pause"]={"step_before":pause_before,"step_after":tick,
                        "wall_wait_s":item["response"]["seconds"],"sim_time_advanced_s":(tick-pause_before)*DT,
                        "wheel_targets_before":pause_targets,"physics_frozen":True}
                    # Resume only zero targets, obtain a genuinely new exposure,
                    # then check the source proposal against the new observation.
                    for _ in range(12):step("post_model_fresh_observation",abrupt_stop=True)
                    item["commit"]=observer.assess(value,key,source_frame,tick*DT)
                    report["decision_probe"]["turns"].append(item);save()
                    if not item["commit"]["admitted"]:
                        item["execution"]="rejected_before_nonzero_write"
                        break
                    skill=value["skill"]
                    if skill in {"observe","stop"}:
                        item["execution"]="nonmotion_proposal"
                        observer.last_feedback={"skill":skill,"goal_status":"unchanged","needs_new_vlm_decision":True}
                        save()
                        if skill=="stop":break
                        continue
                    current=ObservationKey(**item["commit"]["new_key"])
                    amount=value["args"]["signed_distance_m"] if skill=="translate" else math.radians(value["args"]["signed_angle_deg"])
                    req=MotionRequest(f"native_vlm_{turn}",current,skill,amount,"approach")
                    contract.submit(req,current)
                    before=samples[-1];v,w=item["commit"]["v"],item["commit"]["w"]
                    horizon=item["commit"]["geometry"]["required_evidence_horizon_s"]
                    fixture=MotionLease(req.request_id,observer.anchor,tick*DT,tick*DT+.2+horizon,True,False,v,w,horizon,
                        kind="privileged_fixed_setup_diagnostic")
                    gate_context={"request_id":req.request_id,"anchor_id":observer.anchor,"tracking_valid":True,"lease":fixture}
                    baseline=before["encoder_s_m"] if skill=="translate" else before["gyro_yaw_rad"]
                    for action_step in range(24):
                        gate_context["tracking_valid"]=observer.monitor.snapshot(tick*DT)["consistent"]
                        row=step(req.request_id,v,w)
                        progress=(row["encoder_s_m"] if skill=="translate" else row["gyro_yaw_rad"])-baseline
                        feedback=contract.tick(progress,(action_step+1)*DT,pose_valid=gate_context["tracking_valid"])
                        if feedback:break
                    if feedback is None:raise RuntimeError("bounded_model_segment_did_not_end")
                    gate_context=None
                    stop_row=row;after=stop_and_hold(req.request_id+"_stop")
                    y0,y1=yaw(before["root_quat_xyzw_eval_only"]),yaw(after["root_quat_xyzw_eval_only"])
                    delta=np.array(after["root_pos_w_eval_only"])[:2]-np.array(before["root_pos_w_eval_only"])[:2]
                    result={"name":req.request_id,"skill":skill,"request":asdict(req),"feedback":asdict(feedback),
                        "start_step":before["step"],"stop_command_step":stop_row["step"],"settled_step":after["step"],
                        "encoder_distance_m":after["encoder_s_m"]-before["encoder_s_m"],
                        "gyro_yaw_rad":after["gyro_yaw_rad"]-before["gyro_yaw_rad"],
                        "gt_forward_eval_only_m":float(delta@np.array([math.cos(y0),math.sin(y0)])),
                        "gt_yaw_eval_only_rad":wrap(y1-y0),
                        "braking_translation_eval_only_m":float(np.linalg.norm(np.array(after["root_pos_w_eval_only"])[:2]-np.array(stop_row["root_pos_w_eval_only"])[:2])),
                        "braking_rotation_eval_only_rad":abs(wrap(y1-yaw(stop_row["root_quat_xyzw_eval_only"])))}
                    item["execution"]="VLM_selected_fixed_setup_short_segment"
                    item["feedback"]=asdict(feedback);item["post_stop_target"]=observer.frame["target"]
                    item["request_replay_reaccepted"]=contract.submit(req,current)
                    observer.last_feedback=asdict(feedback)
                    report["segments"].append(result);save()
                    print("VLM_SEGMENT "+json.dumps(result),flush=True)
                (out/"sensor_context_events.json").write_text(json.dumps(observer.events,indent=2)+"\n")
                report["contract_snapshot"] = contract.snapshot()
                report["captures"] = captures
                report["physics_step_callback_dts_s"] = physics_step_dts
                report["completed_steps"] = tick
                report["sim_seconds"] = tick*DT
                report["commanded_nonzero_wheel_frames"] = sum(max(abs(v) for v in s["wheel_targets_rad_s"])>0 for s in samples)
                report["maximum_center_displacement_eval_only_m"] = max(float(np.linalg.norm(np.array(s["root_pos_w_eval_only"])[:2]-containment_origin)) for s in samples)
                limits = protocol["checks_predeclared"]
                segments = report["segments"]
                def metric_ok(s):
                    if s["skill"] == "translate":
                        return abs(s["encoder_distance_m"]-s["gt_forward_eval_only_m"]) < limits["linear_encoder_vs_gt_error_m"]
                    return abs(s["gyro_yaw_rad"]-s["gt_yaw_eval_only_rad"]) < limits["gyro_integral_vs_gt_error_rad"]
                turns=report["decision_probe"]["turns"]
                report["checks"]={
                    "native_fixed_disk_setup":not hits and support and ground in positive_hits,
                    "at_least_one_actual_VLM_call":report["model_calls"]>0,
                    "all_waits_stop_and_freeze_physics":all(t["pause"]["sim_time_advanced_s"]==0 and max(abs(x) for x in t["pause"]["wheel_targets_before"])==0 for t in turns),
                    "each_commit_has_new_exposure":all(t["commit"]["commit_frame_id"]>t["commit"]["source_frame_id"] for t in turns),
                    "actual_model_selected_motion_executed":len(segments)>0,
                    "no_distance_based_arrival":all(not t["parsed"]["arrival_claim"] for t in turns) and all(s["feedback"]["goal_status"]=="unchanged" for s in segments),
                    "short_segments_end_and_do_not_resume":all(s["feedback"]["needs_new_vlm_decision"] and not t.get("request_replay_reaccepted",False) for s,t in zip(segments,[t for t in turns if t.get("feedback")])),
                    "nominal_geometry_keeps_motor_authority_off":all(not t["commit"]["geometry"]["motion_authorized"] and not t["commit"]["general_motor_permission"] for t in turns),
                    "all_executed_segments_have_geometry_and_revalidation":all(t["commit"]["admitted"] and t["commit"]["geometry"]["geometry_supported"] for t in turns if t.get("feedback")),
                    "bounded_braking":all(s["braking_translation_eval_only_m"]<.004 and s["braking_rotation_eval_only_rad"]<math.radians(.5) for s in segments),
                    "no_environment_contact":not any(c["environment_collision"] for c in contacts),
                    "no_nonfloor_tensor_contact":all(np.linalg.norm(np.array(body["net_force_w_eval_only_N"])-np.array(body["floor_force_w_eval_only_N"]))<1. for s in samples for body in s["contacts_tensor_eval_only"]),
                    "physics_clock_120hz":all(abs(s["clock_probe_inferred_dt_eval_only_s"]-DT)<1e-5 for s in samples if s["clock_probe_inferred_dt_eval_only_s"] is not None),
                    "every_capture_is_new":all(c["rgb_frame"]==[i+1] and c["depth_frame"]==[i+1] for i,c in enumerate(captures)),
                    "capture_timestamps_match_physics":all(abs(c[key][0]-c["time_s"])<2e-5 for c in captures for key in ["rgb_sensor_timestamp_s","depth_sensor_timestamp_s"]),
                    "fixed_disk_not_moved":report["maximum_center_displacement_eval_only_m"]<.028,
                    "no_ground_fall":all(abs(s["root_pos_w_eval_only"][2])<.03 for s in samples)}
                report["checks"]={k:bool(v) for k,v in report["checks"].items()}
                report["physics_clock_method"] = "independent invisible noncolliding free-fall dv/g; callbacks retained only as diagnostics"
                report["status"] = "passed" if all(report["checks"].values()) else "failed_checks"
                report["limitations"]=["Fixed-start centimetre VLM-selected diagnostic only; no successful full approach, arrival or retreat.",
                    "Physics is frozen during inference and geometry calculation; this is not continuous-time or real-time acceptance.",
                    "Motor authority remains a privileged fixed-disk setup certificate with emergency GT containment; nominal depth/pose budgets stay uncalibrated.",
                    "VLM-proposed target region is measured geometrically, not a validated instance association or calibrated confidence interval."]
                from PIL import Image
                for label, frame in [("first", captures[0]), ("last", captures[-1])]:
                    data = np.load(out / f"rgbd_{frame['step']:05d}.npz")
                    Image.fromarray(data["rgb"]).save(out / f"rgb_{label}.png")
                save()
                print("MOTION_RUNTIME_RESULT "+json.dumps({"status":report["status"],"checks":report["checks"]}), flush=True)
                if report["status"] != "passed":
                    raise SystemExit(2)
            except BaseException:
                if robot is not None:
                    try:
                        robot.actuators.target_command.velocity.torch.zero_()
                        robot.write_data_to_sim()
                        # Application shutdown follows; do not run additional motion on an unknown state.
                    except Exception:
                        pass
                if report["status"] not in {"passed", "failed_checks"}:
                    report["status"] = "runtime_error"
                    report["error"] = traceback.format_exc()
                save()
                raise
    except Exception:
        if report["status"] != "runtime_error":
            report["status"] = "launch_error"
            report["error"] = traceback.format_exc()
        save()
        return 2
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
