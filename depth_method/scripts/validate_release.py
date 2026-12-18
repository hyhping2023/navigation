"""Register engineering evidence without rewriting any radar/classroom archive."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]; WORKSPACE = ROOT.parent


def read(path): return json.loads(path.read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


selection = read(ROOT/'final_selection.json')
baseline = read(WORKSPACE/'our_method/docs/v8final_registration_20261029/before_manifest.json')
changed_sources = [name for name, value in baseline['frozen_runtime_source_sha256'].items()
                   if sha(WORKSPACE/'our_method'/name) != value]
changed_history = [name for name, value in baseline['protected_sha256'].items()
                   if sha(WORKSPACE/name) != value]
assert len(baseline['frozen_runtime_source_sha256']) == 126 and not changed_sources and not changed_history
v8 = read(WORKSPACE/'our_method/docs/v8final_validation_20261029.json')
for name in ['our_method/final_selection.json', 'our_method/config/method_v8final.json', 'our_method/config/method.json']:
    assert sha(WORKSPACE/name) == v8['documentation_and_registration_sha256'][name]
assert selection['selected_version'] == 'rgbd-v1' and selection['baseline'] == 'v8final'
assert selection['release_status'] == 'engineering_prototype_not_navigation_accepted'
assert not selection['lidar_enabled'] and selection['closed_loop_navigation_runs'] == 0
suite = ET.parse(ROOT/'outputs/tests_20261029.xml').getroot().find('testsuite')
assert int(suite.attrib['tests']) == 38
assert all(int(suite.attrib[k]) == 0 for k in ['errors', 'failures', 'skipped'])
audit = ROOT/selection['offline_evidence']; summary = read(audit/'summary.json')
assert summary['cold_start_frames'] == 18 and summary['cold_start_tracked'] == 16
assert summary['cold_start_nonzero_commands'] == 0
assert summary['closed_loop_v1_navigation_runs'] == 0 and summary['navigation_success_rate'] is None
assert not summary['semantic_detector_executed'] and not summary['lidar_used']
assert read(audit/'browser_validation.json')['passed']
assert read(ROOT/'outputs/scene_check_20261029.json')['active_lidar_prims'] == []
assert len(read(ROOT/'outputs/scene_check_20261029.json')['retained_arm_ends']) == 2
prepared = read(ROOT/'run/release_prepare_20261029/manifest.json')
assert prepared['radar_source_files_verified'] == 126 and not prepared['lidar_enabled']
replay = [json.loads(line) for line in (ROOT/'run/entry_replay_20261029/decisions.jsonl').open()]
assert len(replay) == 6 and all(r['lidar_used'] is False and r['oracle_used'] is False for r in replay)
assert not read(ROOT/'run/entry_replay_20261029/session.json')['native_actuation']

doc_paths = [ROOT/'README.md', ROOT/'docs/V1_DESIGN.md', WORKSPACE/'README.md', WORKSPACE/'AGENTS.md',
             WORKSPACE/'our_method/README.md', WORKSPACE/'our_method/docs/V76_ITERATIONS.md',
             WORKSPACE/'classroom_scene/NAVIGATION_CASES.md']
links = []
for doc in doc_paths:
    for target in re.findall(r'\[[^\]\n]+\]\(([^)]+)\)', doc.read_text()):
        target = target.strip('<>').split('#', 1)[0]
        if not target or re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*:', target): continue
        exists = (doc.parent/target).resolve().exists()
        links.append(dict(document=str(doc.relative_to(WORKSPACE)), target=target, exists=exists))
assert all(item['exists'] for item in links), [x for x in links if not x['exists']]
source_paths = (list((ROOT/'rgbdnav').glob('*.py')) + list((ROOT/'scripts').glob('*.py')) +
                list((ROOT/'tests').glob('*.py')) + list((ROOT/'config').glob('*.json')) +
                list((ROOT/'scenes').glob('*.usda')) + [ROOT/'final_selection.json'])
result = dict(revision='rgbd-v1', baseline='v8final', registered_at_utc=datetime.now(timezone.utc).isoformat(),
    status='engineering_prototype_not_navigation_accepted', checks_passed=True,
    tests=dict(passed=38, failed=0, skipped=0), baseline_source_files_verified=126,
    changed_radar_sources=changed_sources, changed_protected_history=changed_history,
    lidar_used=False, ground_truth_input_to_policy=False,
    scene_check='outputs/scene_check_20261029.json', standalone_report_browser_verified=True,
    document_links_checked=len(links), entry_prepare_passed=True, entry_replay_frames=6,
    offline_initial_frames=18, initialized=16, zero_command_initial_frames=18,
    native_v1_navigation_runs=0, navigation_success_rate=None, semantic_model_executed=False,
    source_sha256={str(path.relative_to(ROOT)): sha(path) for path in source_paths},
    documentation_sha256={str(path.relative_to(WORKSPACE)): sha(path) for path in doc_paths},
    limitations=selection['limitations'])
validation = ROOT/'outputs/release_validation_20261029.json'
if validation.exists(): raise FileExistsError(validation)
validation.write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n')
(ROOT/'outputs/documentation_links_20261029.json').write_text(json.dumps(links, indent=2)+'\n')
inventory = {str(p.relative_to(audit)): sha(p) for p in audit.rglob('*') if p.is_file() and p.name != 'final_artifact_inventory.json'}
(audit/'final_artifact_inventory.json').write_text(json.dumps(dict(files=len(inventory), sha256=inventory,
    scope='Offline development audit only; not a native navigation execution'), indent=2)+'\n')
print(json.dumps({k: result[k] for k in ['status', 'checks_passed', 'tests', 'baseline_source_files_verified',
    'document_links_checked', 'offline_initial_frames', 'native_v1_navigation_runs']}, indent=2))
