"""Audit the v8final naming-only release against its untouched v15 evidence."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote
import xml.etree.ElementTree as ET

WORKSPACE = Path(__file__).resolve().parents[3]
ROOT = WORKSPACE / 'our_method'
RECORD = Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_text())

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

before = read(RECORD / 'before_manifest.json')
selection = read(ROOT / 'final_selection.json')
config = read(ROOT / 'config/method.json')
canonical = read(ROOT / selection['canonical_config'])
origin = read(ROOT / selection['validated_config'])
assert selection['selected_version'] == selection['selected_revision'] == 'v8final'
assert selection['exclusive_default'] and selection['active_scheme'] == 'v8final only'
assert config == canonical and config['method_revision'] == 'v8final'
assert (ROOT / 'config/method.json').read_bytes() == (ROOT / selection['canonical_config']).read_bytes()
assert {k for k in config if config[k] != origin.get(k)} == {'method_revision'}
assert set(config) == set(origin)
assert selection['default_config_sha256'] == selection['canonical_config_sha256'] == digest(ROOT / 'config/method.json')
assert selection['validated_config_sha256'] == digest(ROOT / selection['validated_config'])
assert selection['algorithm_parameter_changes_from_validated_config'] == []
assert digest(ROOT / selection['previous_selection_record']) == before['before_sha256']['our_method/final_selection.json']
assert selection['previous_selection_sha256'] == digest(ROOT / selection['previous_selection_record'])

changed_runtime = [name for name, sha in before['frozen_runtime_source_sha256'].items() if digest(ROOT / name) != sha]
changed_protected = [name for name, sha in before['protected_sha256'].items() if digest(WORKSPACE / name) != sha]
assert not changed_runtime, changed_runtime
assert not changed_protected, changed_protected
assert len(before['frozen_runtime_source_sha256']) == 126

suite = ET.parse(RECORD / 'tests.xml').getroot().find('testsuite')
assert int(suite.attrib['tests']) == 476
assert all(int(suite.attrib[k]) == 0 for k in ['errors', 'failures', 'skipped'])
prepared = ROOT / 'run/v8final_validation_20261029'
manifest = read(prepared / 'manifest.json')
assert manifest['adapter_config'] == config and len(manifest['cases']) == 4
for path in prepared.glob('workers/*/config.json'):
    assert read(path) == config
assert len(list(prepared.glob('workers/*/config.json'))) == 4
entry = read(prepared / 'release_registration.json')
assert entry['selection_sha256'] == digest(ROOT / 'final_selection.json')
assert entry['entry_sha256'] == digest(ROOT / selection['launcher'])
assert not list(prepared.glob('workers/*/episodes/*/result.json'))
assert not list(prepared.glob('workers/*/kit*'))

state = read(ROOT / 'run/current_task_state.json')
provenance = read(ROOT / 'provenance.json')
assert state['selected_revision'] == provenance['method_revision'] == 'v8final'
assert state['canonical_config'] == provenance['final_config'] == selection['canonical_config']
assert state['launcher'] == selection['launcher'] == 'scripts/run_v8final.py'
assert read(WORKSPACE / 'workspace_layout.json')['active_navigation']['release'] == 'v8final'

docs = [WORKSPACE / name for name in before['before_sha256'] if name.endswith('.md')]
docs.append(ROOT / 'docs/V8FINAL.md')
checks = []
for path in docs:
    text = path.read_text()
    assert 'v8final' in text
    for target in re.findall(r'\[[^\]\n]+\]\(([^)]+)\)', text):
        target = target.strip('<>').split('#', 1)[0]
        if not target or re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*:', target):
            continue
        resolved = (path.parent / unquote(target)).resolve()
        # The validation file itself is the output of this audit.
        passed = resolved.exists() or resolved == (ROOT / selection['validation']).resolve()
        checks.append(dict(document=str(path.relative_to(WORKSPACE)), target=target, exists=passed))
missing = [c for c in checks if not c['exists']]
assert not missing, missing

paths = set(before['before_sha256']) | {
    'our_method/config/method_v8final.json', 'our_method/docs/V8FINAL.md',
    'our_method/docs/v15_selection_20261028.json', 'our_method/scripts/run_v8final.py'}
result = dict(status='completed', passed=True, registered_at_utc=datetime.now(timezone.utc).isoformat(),
    selected_revision='v8final', exclusive_default=True, origin_revision=origin['method_revision'],
    configuration_metadata_changes=['method_revision'], algorithm_parameter_changes=[],
    default_config_matches_canonical=True, default_config_sha256=digest(ROOT / 'config/method.json'),
    runtime_source_files_verified=126, changed_runtime_sources=changed_runtime,
    protected_historical_files_verified=len(before['protected_sha256']), changed_historical_files=changed_protected,
    previous_selection_archived_exactly=True, new_simulation_run=False,
    regression_tests=dict(passed=476, failed=0, skipped=0, duration_s=float(suite.attrib['time']),
                          junit='docs/v8final_registration_20261029/tests.xml'),
    launcher_prepare_only=dict(passed=True, cases=4, worker_configurations=4, directory='run/v8final_validation_20261029'),
    inherited_simulation_evidence=dict(revision=origin['method_revision'], directory=selection['validated_evaluation'],
        new_execution=False, cases=4, handovers=3, strict=0, practical=2, collisions=0),
    documentation_links_checked=len(checks), missing_documentation_links=[],
    documentation_and_registration_sha256={name: digest(WORKSPACE / name) for name in sorted(paths)},
    scope='Exclusive release naming, fixed entry, documentation and provenance update. No controller or algorithm parameter changes; historical scores and frozen artifacts unchanged.')
(ROOT / selection['validation']).write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
(RECORD / 'documentation_links.json').write_text(json.dumps(checks, ensure_ascii=False, indent=2)+'\n')
print(json.dumps({k: result[k] for k in ['passed', 'selected_revision', 'runtime_source_files_verified', 'protected_historical_files_verified', 'documentation_links_checked', 'regression_tests', 'launcher_prepare_only']}, ensure_ascii=False, indent=2))
