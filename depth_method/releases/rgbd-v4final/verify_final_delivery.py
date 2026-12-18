"""Verify the active registry, released sources and observed navigation evidence."""
import json
from pathlib import Path
import sys

RELEASE = Path(__file__).resolve().parent
ROOT = RELEASE.parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'depth_method/scripts'))

from run_v4final import read, sha, verified_entry


def main():
    release, _ = verified_entry()
    navigation = release['navigation']
    bindings = read(RELEASE / 'entry_bindings.json')
    bindings.update({navigation['result']: navigation['result_sha256'],
                     navigation['report']: navigation['report_sha256']})
    for path, digest in bindings.items():
        if sha(ROOT / path) != digest:
            raise ValueError('Released evidence differs: ' + path)
    archive = ROOT / release['previous_final_archive']
    for path, digest in read(archive / 'archive_sha256.json').items():
        if sha(archive / path) != digest:
            raise ValueError('Previous release archive differs: ' + path)
    print(json.dumps(dict(passed=True, selected_version=release['selected_version'],
                          policy_variant=release['policy_variant'], source_files=release['source_files'],
                          engineering_passed=release['engineering']['passed'],
                          task_passed=navigation['practical_success']), indent=2))


if __name__ == '__main__':
    main()
