"""Current RGB-D v4 development entry, selected by its explicit registration."""
import hashlib
import json
import os
from pathlib import Path
import sys


def main():
    root=Path(__file__).resolve().parents[2]
    if (root/'depth_method/v4_final_selection.json').exists():
        entry=root/'depth_method/scripts/run_v4final.py'
        os.execv(sys.executable,[sys.executable,str(entry),*sys.argv[1:]])
    registration=json.loads((root/'depth_method/v4_development_selection.json').read_text())
    entry=(root/registration['entry']).resolve()
    candidates=(root/'depth_method/candidates').resolve()
    if (registration.get('generation')!='rgbd-v4' or not entry.is_relative_to(candidates)
            or not registration['candidate'].startswith('rgbd-v4-target-centered-dev-v')):
        raise ValueError('Explicit v4 candidate registration required')
    release=json.loads(entry.with_name('release.json').read_text())
    manifest=hashlib.sha256(entry.with_name('source_sha256.json').read_bytes()).hexdigest()
    if release['selected_version']!=registration['candidate'] or manifest!=registration['source_manifest_sha256']:
        raise ValueError('V4 entry and frozen source registration differ')
    os.execv(sys.executable,[sys.executable,str(entry),*sys.argv[1:]])


if __name__=='__main__':main()
