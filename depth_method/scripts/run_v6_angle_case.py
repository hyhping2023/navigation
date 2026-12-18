"""Run the isolated V6 fixed-height angle comparison on the frozen V5 policy."""
from pathlib import Path
import sys

from run_v4final import ROOT, load_module, read, sha

DEPTH = ROOT / 'depth_method'
V5 = DEPTH / 'releases/rgbd-v5final'
NAMES = ('mount.usda', 'camera.json', 'self_depth.npy')


def main():
    sys.dont_write_bytecode = True
    manifest_path = V5 / 'release_selection.json'
    if sha(manifest_path) != read(DEPTH / 'v5_final_selection.json')['release_sha256']:
        raise ValueError('Expected frozen V5 release')
    manifest = read(manifest_path)
    launcher = V5 / 'source/run_v5.py'
    if sha(launcher) != manifest['launcher_sha256']:
        raise ValueError('Unexpected V5 launcher')
    runtime = load_module('frozen_v5_for_v6_angle_case', launcher)
    runtime.PACKAGE = V5 / 'source/depth_method/rgbd_v5'
    runtime.VERSION = 'rgbd-v5final'
    if runtime.package_hashes(runtime.PACKAGE) != manifest['files']:
        raise ValueError('Unexpected V5 package')
    from_frozen = runtime.check_binding

    def check_binding(evaluation):
        prepared = from_frozen(evaluation)
        if runtime.package_hashes(prepared) != manifest['files']:
            raise ValueError('Unexpected prepared V5 package')
        return prepared

    runtime.check_binding = check_binding
    load_dispatch = runtime.load_module

    def with_v6_angle(name, path):
        dispatch = load_dispatch(name, path)
        configure_parent = dispatch.configure_adapter

        def configure(candidate):
            adapter, validate_parent = configure_parent(candidate)
            adapt_parent = adapter.adapted_source
            validate_job = adapter.validate_job

            def validate(job, expected_candidate):
                receipt = validate_job(job, expected_candidate)
                scene = Path(job['scene'])
                asset_receipt = read(scene.parent / 'v6_asset_binding.json')
                profile = job.get('v6_asset_profile', 'v6_pitch35')
                if profile not in ('v6_pitch35', 'v6_shoulder35'):
                    raise ValueError('Unknown V6 angle assets')
                assets = DEPTH / 'assets' / profile
                if {name: sha(assets / name) for name in NAMES} != asset_receipt['files']:
                    raise ValueError('V6 camera assets changed')
                if (sha(scene) != asset_receipt['scene_sha256']
                        or f'/depth_method/assets/{profile}/mount.usda@' not in scene.read_text()):
                    raise ValueError('V6 angle layer missing from the scene')
                if job.get('v6_camera') != read(assets / 'camera.json'):
                    raise ValueError('Controller camera profile differs from mounted camera')
                return dict(receipt, camera_experiment='v6_pitch35_fixed', height_control='fixed',
                            angle_asset_sha256=asset_receipt['files'])

            def adapt(source, preflight):
                result = adapt_parent(source, preflight)
                load = '        config=load_job_navigation_config(root,job)'
                return dispatch.replace_once(result, load, load + """
        camera=job['v6_camera']
        profile=job.get('v6_asset_profile','v6_pitch35')
        config['camera']['pitch_down_deg']=camera['depth_pitch_down_deg']
        config['camera']['mount_position_base_m']=camera['mount_position_base_m']
        config['development']['rgb']['pitch_down_deg']=camera['rgb_pitch_down_deg']
        config['development']['self_depth_template']=str(Path(job['workspace'])/'depth_method/assets'/profile/'self_depth.npy')
        write('v6_angle_runtime.json',dict(profile=camera, lift_mode='fixed',
            controller='rgbd-v5final', overlay=profile))""")

            adapter.adapted_source = adapt
            adapter.validate_job = validate
            return adapter, validate_parent

        dispatch.configure_adapter = configure
        return dispatch

    runtime.load_module = with_v6_angle
    runtime.main()


if __name__ == '__main__':
    main()
