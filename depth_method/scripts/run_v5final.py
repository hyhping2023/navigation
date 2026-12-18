"""Verify, prepare or run the frozen RGB-D v5 final release."""
from pathlib import Path
import sys

from run_v4final import ROOT, load_module, read, sha

VERSION = 'rgbd-v5final'
RELEASE = ROOT / 'depth_method/releases' / VERSION


def main():
    sys.dont_write_bytecode = True
    selected = read(ROOT / 'depth_method/v5_final_selection.json')
    manifest = RELEASE / 'release_selection.json'
    if (selected['selected_version'] != VERSION or sha(manifest) != selected['release_sha256']
            or sha(Path(__file__)) != selected['entry_sha256']):
        raise ValueError('V5 final registration or entry changed')
    release = read(manifest)
    launcher = RELEASE / 'source/run_v5.py'
    if release['selected_version'] != VERSION or sha(launcher) != release['launcher_sha256']:
        raise ValueError('V5 final launcher differs from its registration')

    runtime = load_module('frozen_rgbd_v5_final_runtime', launcher)
    package = RELEASE / 'source/depth_method/rgbd_v5'
    if (runtime.BASE_RELEASE != release['parent_release_sha256']
            or runtime.package_hashes(package) != release['files']):
        raise ValueError('V5 final sources differ from their registration')
    runtime.PACKAGE = package
    runtime.VERSION = VERSION
    check_binding = runtime.check_binding

    def check_final_binding(evaluation):
        prepared = check_binding(evaluation)
        if read(evaluation / 'v5_binding.json')['files'] != release['files']:
            raise ValueError('Prepared job does not use the V5 final release sources')
        return prepared

    runtime.check_binding = check_final_binding
    runtime.main()


if __name__ == '__main__':
    main()
