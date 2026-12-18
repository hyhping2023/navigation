"""Verify or run the frozen V6 simulation package."""
import hashlib
import json
import os
from pathlib import Path
import sys


VERSION = 'v6-sim'
ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / 'depth_method/releases' / VERSION
SELECTION = ROOT / 'depth_method/v6_sim_selection.json'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify():
    selected = json.loads(SELECTION.read_bytes())
    manifest = RELEASE / 'release_selection.json'
    if (selected['selected_version'] != VERSION
            or digest(Path(__file__)) != selected['entry_sha256']
            or digest(manifest) != selected['release_sha256']):
        raise ValueError('V6 simulation entry or release registration changed')
    release = json.loads(manifest.read_bytes())
    if release['selected_version'] != VERSION:
        raise ValueError('Unexpected V6 release version')
    for base, entries in ((RELEASE, release['files']), (ROOT, release['dependencies'])):
        for relative, expected in entries.items():
            path = base / relative
            if not path.is_file() or digest(path) != expected:
                raise ValueError(f'V6 simulation file missing or modified: {path}')
    return release


def main():
    release = verify()
    args = sys.argv[1:]
    if args == ['verify']:
        print(json.dumps({
            'selected_version': VERSION,
            'verified_release_files': len(release['files']),
            'verified_shared_dependencies': len(release['dependencies']),
            'validation_scope': release['validation']['scope'],
        }, indent=2))
        return
    script = RELEASE / 'source/scripts/run_v6.py'
    os.execv(sys.executable, [sys.executable, '-B', str(script), *args])


if __name__ == '__main__':
    main()
