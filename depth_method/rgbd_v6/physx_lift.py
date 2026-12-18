"""Exercise a z-axis prismatic lift and record measured rigid-body feedback in PhysX."""
import argparse
import json
import math
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    assets = Path(__file__).resolve().parents[1] / 'assets/v6_shoulder35'
    low = json.loads((assets / 'camera.json').read_bytes())['mount_position_base_m'][2]
    high = json.loads((assets / 'lift.json').read_bytes())['search_optical_height_m']
    parser.add_argument('--travel-m', type=float, default=high - low)
    add_launcher_args(parser)
    args = parser.parse_args()
    if not math.isfinite(args.travel_m) or args.travel_m <= 0:
        parser.error('--travel-m must be finite and positive')
    args.headless = True

    import isaaclab.sim as sim_utils
    from isaaclab_physx.physics import PhysxCfg

    dt = 1 / 120
    cfg = sim_utils.SimulationCfg(dt=dt, device=args.device, physics=PhysxCfg(), gravity=(0., 0., 0.))
    with launch_simulation(cfg, args):
        from pxr import Gf, UsdGeom, UsdPhysics
        from isaaclab_physx.physics.physx_manager import PhysxManager

        sim = sim_utils.SimulationContext(cfg)
        stage = sim.stage

        def body(path, z, mass, fixed=False):
            node = UsdGeom.Cube.Define(stage, path)
            node.CreateSizeAttr(.12)
            node.AddTranslateOp().Set(Gf.Vec3d(0., 0., z))
            UsdPhysics.RigidBodyAPI.Apply(node.GetPrim()).CreateKinematicEnabledAttr(fixed)
            UsdPhysics.MassAPI.Apply(node.GetPrim()).CreateMassAttr(mass)
            return node.GetPath()

        base = body('/World/LiftTestBase', 0., 25., fixed=True)
        upper = body('/World/LiftTestCarriage', .65, 10.)
        joint = UsdPhysics.PrismaticJoint.Define(stage, '/World/LiftAxis')
        joint.CreateBody0Rel().SetTargets([base])
        joint.CreateBody1Rel().SetTargets([upper])
        joint.CreateLocalPos0Attr(Gf.Vec3f(0., 0., .65))
        joint.CreateAxisAttr('Z')
        joint.CreateLowerLimitAttr(0.)
        joint.CreateUpperLimitAttr(args.travel_m)
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), 'linear')
        drive.CreateTypeAttr('force')
        drive.CreateStiffnessAttr(50000.)
        drive.CreateDampingAttr(1500.)
        drive.CreateMaxForceAttr(2500.)
        engagement = drive.CreateTargetPositionAttr(0.)
        sim.reset()

        view = PhysxManager.backend.simulation_view.create_rigid_body_view(str(upper))
        rows = []
        duration = 2. * args.travel_m / .03 + 2.
        steps = math.ceil(duration / dt) + 1
        for step in range(steps):
            t = step * dt
            command = max(0., min(args.travel_m, .03 * t, .03 * (duration - t)))
            engagement.Set(command)
            sim.step(render=False)
            if step % 6 == 0:
                actual = view.get_transforms().numpy()[0, :3]
                rows.append(dict(time_s=(step + 1) * dt, requested_m=command,
                                 measured_m=float(actual[2] - .65),
                                 horizontal_displacement_m=math.hypot(*actual[:2])))
        result = dict(scope='PhysX prismatic bench with fixed base and proxy mass',
                      feedback_hz=20, steps=steps, travel_m=args.travel_m, minimum_measured_m=min(r['measured_m'] for r in rows),
                      maximum_measured_m=max(r['measured_m'] for r in rows),
                      max_xy_m=max(r['horizontal_displacement_m'] for r in rows),
                      final_measured_m=rows[-1]['measured_m'],
                      maximum_tracking_error_m=max(abs(r['measured_m'] - r['requested_m']) for r in rows),
                      samples=rows)
        args.output.write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps({name: value for name, value in result.items() if name != 'samples'}))


if __name__ == '__main__':
    main()
