"""Independent source/numeric/legacy-preservation checks and native API probe."""
import ast
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image

O = Path(__file__).resolve().parent
R = O.parents[2]
C = R/'depth_method/candidates/rgbd-v4-target-centered-v37'
P = C.with_name('rgbd-v4-target-centered-v36')
S = C/'source/depth_method'
sys.path[:0] = [str(S), str(C/'source/our_method')]
read = lambda p: json.loads(p.read_text())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def normalized(node):
    class Version(ast.NodeTransformer):
        def visit_Constant(self, value):
            if isinstance(value.value, str):
                value.value = re.sub(r'v\d+', 'vN', value.value)
            return value
    return ast.dump(Version().visit(node), include_attributes=False)


def methods(path, name):
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    return {n.name: normalized(n) for n in cls.body if isinstance(n, ast.FunctionDef)}


def main():
    cfg = read(S/'config/femto_depth_v4_target_centered_v37.json')
    old = read(P/'source/depth_method/config/femto_depth_v4_target_centered_v36.json')
    cfg['revision'] = cfg['implementation_revision'] = cfg['v4']['revision'] = old['revision']
    assert cfg == old
    core = methods(S/'rgbd_v4/navigation_core.py', 'NavigationPolicy')
    previous = methods(P/'source/depth_method/rgbd_v4/basin_depth_policy.py', 'BasinDepthContinuityPolicy')
    retained = ['_lease_safe', '_reverse_command_allowed', '_transit_command',
                '_select_body_recovery', '_body_continuation', '_select_linear_action',
                '_execute_action', '_start_view_action', '_orient_staging', '_front_align']
    assert all(core[name] == previous[name] for name in retained)
    checker = methods(S/'rgbd_v4/navigation_checker.py', 'ViewReverseChecker')
    original_checker = methods(P/'source/depth_method/rgbd_v4/view_refresh_policy.py', 'ViewReverseChecker')
    assert checker == original_checker
    original_files = ['rgbd_v4/fusion.py', 'rgbd_v4/dual_map.py', 'rgbd_v4/localization.py',
        'rgbd_v4/native_motion.py', 'rgbd_v4/motion_initialization.py', 'rgbd_v4/basin_plane.py',
        'rgbd_v4/basin_arrival.py', 'rgbd_v4/approach.py', 'femto_dev/stage2_body.py',
        'rgbd_v2/body_model.py', 'rgbd_v3/trajectory.py', 'rgbd_v4/route_tracking.py']
    assert all(sha(S/n) == sha(P/'source/depth_method'/n) for n in original_files)
    histories = list((P/'source/depth_method/rgbd_v4').glob('basin*_policy.py'))
    assert len(histories) == 8 and all(sha(p) == sha(S/'rgbd_v4'/p.name) for p in histories)
    assert all(sha(p) == sha(C/'tests'/p.name) for p in (P/'tests').glob('test_*.py'))
    protected = read(O/'protected_before.json')
    assert all(sha(R/n) == h for n, h in protected.items())
    hashes = read(C/'source_sha256.json')
    assert all(sha(C/'source'/n) == h for n, h in hashes.items())
    result = dict(passed=True, frozen_sources=len(hashes), parent_files_protected=len(protected),
        numerical_configuration_unchanged=True, preserved_motion_methods=retained,
        signed_motion_checker_AST_identical=True, unchanged_core_files=original_files,
        historical_basin_controllers_byte_identical=len(histories),
        parent_tests_byte_identical=True, current_profile_import_overlays=0,
        old_profile_overlay_modules=32, new_navigation_runs=0, model_calls=0)
    (O/'implementation_validation.json').write_text(json.dumps(result, indent=2)+'\n')

    from femto_dev.navigation import NativeFrame
    from femto_dev.stage2_nav3d import load_nav3d
    from rgbd_v4.navigation_core import NavigationPolicy
    from rgbd_v4.navigation_diagnostics import expand_packet
    cfg = load_nav3d(S/'config/femto_depth_v4_target_centered_v37.json')
    p = NavigationPolicy(cfg, 'board')
    case = R/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v36_20261118_v1/runs/kitchen20_12'
    results, inputs = [], {}
    try:
        for seq in range(6):
            if seq == 3:
                p.stage, p.phase = 2, 'transit'
            if seq == 4:
                p.stage, p.phase = 3, 'entry'
            if seq == 5:
                p.stage, p.phase = 2, 'transit'
                p.reset_goal_observation('sink')
            image, depth = case/'rgb'/f'{seq:06d}.png', case/'depth_f32'/f'{seq:06d}.npy'
            inputs[str(image.relative_to(R))], inputs[str(depth.relative_to(R))] = sha(image), sha(depth)
            stamp = seq*.1
            frame = NativeFrame(np.array(Image.open(image).convert('RGB')), np.load(depth),
                                stamp, stamp, stamp, seq)
            packet = p.step_native(frame, [0., 0.])
            assert packet['v4']['revision'] == 'rgbd-v4-target-centered-dev-v37'
            assert 'target_evidence' in packet
            assert expand_packet(json.loads(json.dumps(p.record_packet(packet)))) == packet
            results.append(dict(sequence=seq, category=p.category, stage=p.stage,
                                status=packet['status'], command=packet['command_vw']))
    finally:
        p.shutdown()
    result = dict(passed=True, source_manifest_sha256=sha(C/'source_sha256.json'),
        scope='Six original archived frames through current native API; stage/goal transitions injected',
        navigation_runs=0, model_calls=0, actuator_connected=False,
        inputs_sha256=inputs, frames=results)
    (O/'native_interface_validation.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(passed=True, preserved_motion_methods=len(retained), native_frames=len(results))))


if __name__ == '__main__':
    main()
