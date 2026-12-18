"""Audit isolated environment artifacts; no navigation or model inference."""
import ast
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image
from pxr import Usd, UsdGeom

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent
RUN = ROOT / 'outputs/scene_review_20261029_v3'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def main():
    checks = {}
    locked = read(ROOT / 'logs/original_asset_lock.json')
    changed = [name for name, digest in locked.items() if sha(WORK / name) != digest]
    checks['original_asset_and_runtime_hashes_unchanged'] = not changed
    scene = ROOT / 'scenes/three_room_v1.usda'
    stage = Usd.Stage.Open(str(scene))
    checks['composition'] = not stage.GetCompositionErrors()
    checks['metric_z_up'] = UsdGeom.GetStageMetersPerUnit(stage) == 1 and UsdGeom.GetStageUpAxis(stage) == 'Z'
    launch = read(RUN / 'launch.json')
    checks['native_run_matches_current_scene'] = sha(scene) == launch['scene_sha256'] == read(ROOT / 'config/build_receipt.json')['scene_sha256']
    checks['frozen_scene_unchanged'] = sha(RUN / 'scene_snapshot.usda') == launch['frozen_scene_sha256']
    inspection = read(RUN / 'inspection.json')
    checks['native_scene_checks'] = inspection['all_checks_passed'] and len(inspection['route_checks']) == 4
    checks['no_navigation_claimed'] = inspection['new_navigation_episodes'] == 0
    checks['nine_native_frames_1440x900'] = len(inspection['captures']) == 9 and all(Image.open(RUN / cap['file']).size == (1440,900) for cap in inspection['captures'])
    browser = read(ROOT / 'logs/browser_validation.json')
    checks['browser_checks'] = browser['status'] == 'passed' and all(c['passed'] for c in browser['checks'])
    checks['html_receipt'] = sha(ROOT / 'index.html') == read(ROOT / 'logs/report_build_receipt.json')['report_sha256']
    for path in (ROOT / 'scripts').glob('*.py'):
        ast.parse(path.read_text(), filename=str(path))
    checks['python_sources_parse'] = True
    files = [p for p in ROOT.rglob('*') if p.is_file() and p.suffix != '.log' and '__pycache__' not in p.parts and p.name != 'delivery_validation.json']
    result = dict(recorded_at_utc=datetime.now(timezone.utc).isoformat(),status='passed' if all(checks.values()) else 'failed',checks=checks,original_locked_files=len(locked),original_changed_files=changed,static_route_pose_samples=sum(r['sampled_poses'] for r in inspection['route_checks']),new_navigation_episodes=0,files_sha256={str(p.relative_to(ROOT)):sha(p) for p in sorted(files)})
    (ROOT / 'logs/delivery_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='files_sha256'},ensure_ascii=False))
    assert result['status'] == 'passed'


if __name__ == '__main__':
    main()
