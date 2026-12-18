"""Bounded native wheel/encoder/IMU experiment; no target navigation policy.

Setup-only PhysX queries certify a fixed disk. A privileged displacement guard
keeps this diagnostic inside that disk; this is NOT a deployable memory guard.
Only wheel encoders and raw IMU supply progress to SegmentContract.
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
    args = parser.parse_args()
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
                gate = LatchedMotionGate(allow_fixed_setup_diagnostic=args.gate_fault_probe)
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

                for spec in protocol["steps"]:
                    observation_id += 1
                    key = ObservationKey("fixed_start_probe", "no_arrival_target", 0, observation_id, 0)
                    request = MotionRequest(spec["name"], key, spec["skill"], spec["amount"], "diagnostic")
                    contract.submit(request, key)
                    before = samples[-1]
                    baseline = before["encoder_s_m"] if spec["skill"] == "translate" else before["gyro_yaw_rad"]
                    sign = math.copysign(1, spec["amount"])
                    for action_step in range(240):
                        row = step(spec["name"], sign*.03 if spec["skill"] == "translate" else 0.,
                                   sign*.1 if spec["skill"] == "rotate" else 0.)
                        progress = (row["encoder_s_m"] if spec["skill"] == "translate" else row["gyro_yaw_rad"])-baseline
                        feedback = contract.tick(progress, (action_step+1)*DT,
                            checkpoint=("checkpoint_encoder_m" in spec and abs(progress) >= spec["checkpoint_encoder_m"]),
                            cancelled=("cancel_after_s" in spec and (action_step+1)*DT >= spec["cancel_after_s"]))
                        if feedback:
                            break
                    if not feedback:
                        raise RuntimeError("Motion contract did not terminate")
                    stop_row = row
                    after = stop_and_hold(spec["name"]+"_stop")
                    y0, y1 = yaw(before["root_quat_xyzw_eval_only"]), yaw(after["root_quat_xyzw_eval_only"])
                    delta = np.array(after["root_pos_w_eval_only"])[:2]-np.array(before["root_pos_w_eval_only"])[:2]
                    gt_forward = float(delta @ np.array([math.cos(y0), math.sin(y0)]))
                    result = {"name": spec["name"], "skill": spec["skill"], "request": asdict(request),
                        "feedback": asdict(feedback), "start_step": before["step"], "stop_command_step": stop_row["step"],
                        "settled_step": after["step"], "encoder_distance_m": after["encoder_s_m"]-before["encoder_s_m"],
                        "encoder_yaw_rad": after["encoder_yaw_rad"]-before["encoder_yaw_rad"],
                        "gyro_yaw_rad": after["gyro_yaw_rad"]-before["gyro_yaw_rad"],
                        "gt_forward_eval_only_m": gt_forward, "gt_yaw_eval_only_rad": wrap(y1-y0),
                        "braking_translation_eval_only_m": float(np.linalg.norm(np.array(after["root_pos_w_eval_only"])[:2]-np.array(stop_row["root_pos_w_eval_only"])[:2])),
                        "braking_rotation_eval_only_rad": abs(wrap(y1-yaw(stop_row["root_quat_xyzw_eval_only"])))}
                    if spec["name"] == "forward_checkpoint":
                        result["duplicate_reaccepted"] = contract.submit(request, key)
                        replay_start = samples[-1]
                        for _ in range(24):
                            step("finished_request_replay_idle", abrupt_stop=True)
                        result["replay_idle_displacement_eval_only_m"] = float(np.linalg.norm(
                            np.array(samples[-1]["root_pos_w_eval_only"])[:2]-np.array(replay_start["root_pos_w_eval_only"])[:2]))
                    report["segments"].append(result)
                    save()
                    print("MOTION_SEGMENT " + json.dumps(result), flush=True)
                if args.gate_fault_probe:
                    from dataclasses import replace
                    from vlm_memory_lab.estimation.depth_motion import optical_to_base
                    from vlm_memory_lab.geometry.free_volume import FreeVolumeMemory
                    from vlm_memory_lab.geometry.swept_body import SweptBodyGuard
                    report["gate_probe"]={"scope":"fixed-start injected-fault actuator test; not autonomous retreat",
                        "movement_authority":"privileged fixed setup certificate only",
                        "faults":[],"checks":{}}
                    for index,cause in enumerate(protocol["gate_faults_predeclared"]):
                        observation_id+=1
                        key=ObservationKey("fixed_start_gate_probe","no_arrival_target",0,observation_id,0)
                        request_id="gate_fault_"+str(index)
                        request=MotionRequest(request_id,key,"translate",.05,"diagnostic")
                        contract.submit(request,key)
                        before=samples[-1]
                        fixture=MotionLease(request_id,"gate_local_anchor",tick*DT,tick*DT+2.,True,False,.03,0.,.3,
                                            kind="privileged_fixed_setup_diagnostic")
                        healthy={"request_id":request_id,"anchor_id":"gate_local_anchor","tracking_valid":True,"lease":fixture}
                        gate_context=healthy.copy()
                        for _ in range(30):step(request_id+"_move",.03)
                        before_fault=samples[-1]
                        if cause=="tracking_invalid":gate_context["tracking_valid"]=False
                        elif cause=="motion_lease_expired_or_noncausal":
                            gate_context["lease"]=replace(fixture,valid_until_s=tick*DT-.01)
                        else:gate_context["anchor_id"]="changed_localization_epoch"
                        fault=step(request_id+"_fault",.03)
                        feedback=contract.tick(fault["encoder_s_m"]-before["encoder_s_m"],fault["time_s"]-before["time_s"],
                            safety_stop=cause!="tracking_invalid",pose_valid=cause!="tracking_invalid")
                        # Healthy input returns, but this failed request must remain latched.
                        gate_context=healthy.copy()
                        for _ in range(24):step(request_id+"_healthy_input_old_request",.03)
                        gate_context=None
                        after=stop_and_hold(request_id+"_stop")
                        displacement=float(np.linalg.norm(np.array(after["root_pos_w_eval_only"])[:2]-np.array(before_fault["root_pos_w_eval_only"])[:2]))
                        idle=[s for s in samples if fault["step"]<=s["step"]<=after["step"]]
                        item={"injected_cause":cause,"fault_step":fault["step"],"settled_step":after["step"],
                            "gate_event":fault["motion_gate"],"feedback":asdict(feedback) if feedback else None,
                            "fault_before_motor_write":max(abs(x) for x in fault["wheel_targets_rad_s"])==0,
                            "all_post_fault_targets_zero":all(max(abs(x) for x in s["wheel_targets_rad_s"])==0 for s in idle),
                            "motion_before_fault_eval_only_m":float(np.linalg.norm(np.array(before_fault["root_pos_w_eval_only"])[:2]-np.array(before["root_pos_w_eval_only"])[:2])),
                            "braking_translation_eval_only_m":displacement,
                            "detection_to_zero_command_s":0.,"motor_update_period_s":DT,
                            "unused_request_not_queued":contract.active is None}
                        report["gate_probe"]["faults"].append(item)
                        save()
                    # The real front-only depth may prove small free patches,
                    # but must not become a fabricated rear/full-body certificate.
                    latest=captures[-1]
                    measured=np.load(out/f"rgbd_{latest['step']:05d}.npz")
                    volume=FreeVolumeMemory("stationary_reverse_probe",measured["depth_K"],
                        optical_to_base(report["camera_opengl_to_base_row_matrices"]["depth"]))
                    volume.add(measured["depth_optical_z_m"],[0,0,0],latest["time_s"],latest["depth_frame"][0],
                        anchor_id=volume.anchor_id,tracking_valid=True)
                    now=tick*DT
                    reverse=SweptBodyGuard(collision_bounds).assess([0,0,0],-.03,0,.2,
                        lambda vertices,horizon:volume.prove(vertices,now,horizon_s=horizon,anchor_id=volume.anchor_id,static_scene=True),
                        support_valid=True,tracking_valid=True)
                    reverse_id="real_depth_reverse_denial"
                    lease=MotionLease(reverse_id,volume.anchor_id,now,now+1.,reverse["geometry_supported"],False,-.03,0.,.3)
                    gate_context={"request_id":reverse_id,"anchor_id":volume.anchor_id,"tracking_valid":True,"lease":lease}
                    before=samples[-1]
                    for _ in range(30):step("unproven_reverse_must_remain_idle",-.03)
                    gate_context=None
                    after=samples[-1]
                    reverse_rows=samples[before["step"]:]
                    report["gate_probe"]["reverse_denial"]={"geometry":reverse,"first_gate_event":reverse_rows[0]["motion_gate"],
                        "attempted_speed_m_s":-.03,"nonzero_targets":sum(max(abs(x) for x in s["wheel_targets_rad_s"])>0 for s in reverse_rows),
                        "idle_displacement_eval_only_m":float(np.linalg.norm(np.array(after["root_pos_w_eval_only"])[:2]-np.array(before["root_pos_w_eval_only"])[:2])),
                        "pose_origin":"stationary local origin at latest capture; no world pose passed to volume module"}
                    faults=report["gate_probe"]["faults"]
                    report["gate_probe"]["checks"]={
                        "three_injected_faults_reach_motor_boundary":len(faults)==3 and all(f["gate_event"]["reason"]==f["injected_cause"] for f in faults),
                        "physical_motion_precedes_each_fault":all(f["motion_before_fault_eval_only_m"]>.002 for f in faults),
                        "fault_writes_zero_before_next_physics_step":all(f["fault_before_motor_write"] for f in faults),
                        "restored_inputs_do_not_resume_old_request":all(f["all_post_fault_targets_zero"] for f in faults),
                        "fault_stop_within_original_4mm_limit":all(f["braking_translation_eval_only_m"]<.004 for f in faults),
                        "interruption_keeps_goal_unchanged":all(f["feedback"] and f["feedback"]["goal_status"]=="unchanged" and f["unused_request_not_queued"] for f in faults),
                        "unproven_real_depth_reverse_rejected":not reverse["geometry_supported"] and reverse_rows[0]["motion_gate"]["reason"]=="complete_body_volume_unproven",
                        "rejected_reverse_never_writes_nonzero":report["gate_probe"]["reverse_denial"]["nonzero_targets"]==0,
                        "rejected_reverse_stays_stationary":report["gate_probe"]["reverse_denial"]["idle_displacement_eval_only_m"]<.001}
                    report["gate_probe"]["checks"]={k:bool(v) for k,v in report["gate_probe"]["checks"].items()}
                    print("GATE_PROBE_RESULT "+json.dumps(report["gate_probe"]),flush=True)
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
                    return abs(s["encoder_yaw_rad"]-s["gt_yaw_eval_only_rad"]) < limits["rotation_encoder_vs_gt_error_rad"]
                report["checks"] = {
                    "native_fixed_disk_setup": not hits and support,
                    "native_query_positive_control": ground in positive_hits,
                    "six_primitives_executed": len(segments) == 6,
                    "forward_direction": segments[0]["gt_forward_eval_only_m"] > limits["minimum_signed_translation_m"],
                    "reverse_direction": all(segments[i]["gt_forward_eval_only_m"] < -limits["minimum_signed_translation_m"] for i in [1, 5]),
                    "left_right_directions": segments[2]["gt_yaw_eval_only_rad"] > limits["minimum_signed_rotation_rad"] and segments[3]["gt_yaw_eval_only_rad"] < -limits["minimum_signed_rotation_rad"],
                    "encoder_metric_consistency": all(metric_ok(s) for s in segments),
                    "gyro_integral_consistency": all(abs(s["gyro_yaw_rad"]-s["gt_yaw_eval_only_rad"])<limits["gyro_integral_vs_gt_error_rad"] for s in segments),
                    "accelerometer_gravity": abs(np.linalg.norm(report["stationary_calibration"]["mean_acc_body_m_s2"])-9.81)<.2,
                    "bounded_braking": all(s["braking_translation_eval_only_m"]<limits["stop_translation_m"] and s["braking_rotation_eval_only_rad"]<limits["stop_rotation_rad"] for s in segments),
                    "checkpoint_does_not_complete_request": segments[0]["feedback"]["termination_reason"]=="observation_checkpoint" and segments[0]["feedback"]["unused_request_diagnostic_only"]>.45,
                    "finished_request_replay_stays_idle": not segments[0]["duplicate_reaccepted"] and segments[0]["replay_idle_displacement_eval_only_m"]<limits["idle_replay_displacement_m"],
                    "cancel_does_not_resume": segments[4]["feedback"]["termination_reason"]=="cancelled" and contract.active is None,
                    "no_goal_arrival_inferred": all(s["feedback"]["goal_status"]=="unchanged" for s in segments),
                    "no_environment_contact": not any(c["environment_collision"] for c in contacts),
                    "floor_contact_observed": max(sum(body["floor_force_w_eval_only_N"][0][2] for body in s["contacts_tensor_eval_only"]) for s in samples)>100,
                    "no_nonfloor_tensor_contact": all(np.linalg.norm(np.array(body["net_force_w_eval_only_N"])-np.array(body["floor_force_w_eval_only_N"]))<1.
                        for s in samples for body in s["contacts_tensor_eval_only"]),
                    "physics_clock_120hz": all(abs(s["clock_probe_inferred_dt_eval_only_s"]-DT)<1e-5
                        for s in samples if s["clock_probe_inferred_dt_eval_only_s"] is not None),
                    "rgbd_during_motion": len(captures)>30 and all(c["rgb_std"]>5 and c["valid_depth_fraction"]>.01 for c in captures),
                    "every_capture_is_new": all(c["rgb_frame"]==[i+1] and c["depth_frame"]==[i+1]
                        for i, c in enumerate(captures)),
                    "capture_timestamps_match_physics": all(abs(c[key][0]-c["time_s"])<2e-5
                        for c in captures for key in ["rgb_sensor_timestamp_s", "depth_sensor_timestamp_s"]),
                    "fixed_disk_not_moved": report["maximum_center_displacement_eval_only_m"]<protocol["maximum_center_displacement_m"],
                    "no_ground_fall": all(abs(s["root_pos_w_eval_only"][2])<.03 for s in samples),
                }
                report["checks"] = {name: bool(value) for name, value in report["checks"].items()}
                if args.gate_fault_probe:
                    report["checks"].update({"gate_"+k:v for k,v in report["gate_probe"]["checks"].items()})
                report["physics_clock_method"] = "independent invisible noncolliding free-fall dv/g; callbacks retained only as diagnostics"
                report["status"] = "passed" if all(report["checks"].values()) else "failed_checks"
                report["limitations"] = ["Fixed-start centimetre primitive test; no near-target approach or retreat success.",
                    "Privileged setup/containment guards are diagnostic and cannot be used as policy localization.",
                    "No general measured-space motion authorization; fixed setup remains a privileged diagnostic fixture.",
                    "Ideal simulated IMU/encoders are not hardware accuracy or real-time validation.",
                    "No VLM calls, target arrival decisions, SAM or training in this experiment."]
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
