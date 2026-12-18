"""Freeze this independent candidate after its focused behavioral checks."""
import hashlib,json
from pathlib import Path
import xml.etree.ElementTree as ET
p=Path(__file__).resolve().parent;parent=p.with_name('rgbd-v3-circular-navigation-v5');root=p.parents[2]
out=root/'classroom_scene/evaluations/kitchen20_v3_rewrite_20261110_v6'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def write(f,d):f.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
old=json.loads((parent/'source_sha256.json').read_text());names=set(old)|{'depth_method/config/femto_depth_v3_circular_navigation_v6.json'}
hashes={n:sha(p/'source'/n) for n in sorted(names)};write(p/'source_sha256.json',hashes)
xml=ET.parse(out/'development_checks/v3_tests_fixed.xml').getroot();tests=list(xml.iter('testcase'))
assert len(tests)==88 and all(not any(t.find(tag) is not None for tag in ('failure','error','skipped')) for t in tests)
expected={tuple(v) for v in json.loads((parent/'expected_test_cases.json').read_text())}
for t in tests:
 module=t.attrib['classname'].split('.')[-1];expected.add(('depth_method.tests.'+module,t.attrib['name']))
assert len(expected)==1671;write(p/'expected_test_cases.json',sorted(expected))
r=json.loads((parent/'release.json').read_text());r.update(selected_version='rgbd-v3-circular-navigation-dev-v6',policy_revision='rgbd-v3-circular-navigation-dev-v6',
 source_manifest_sha256=sha(p/'source_sha256.json'),entry_sha256=sha(p/'run.py'),parent_source_manifest_sha256=sha(parent/'source_sha256.json'),
 expected_test_cases_sha256=sha(p/'expected_test_cases.json'),frozen_source_files=len(hashes),modified_parent_paths=[n for n in old if old[n]!=hashes[n]],added_parent_paths=sorted(names-set(old)),
 pre_native_revision='bounded_fresh_target_staging_reselection_with_original_strict_standoff_range')
r['modified_parent_source_files']=len(r['modified_parent_paths']);r['added_parent_source_files']=len(r['added_parent_paths']);write(p/'release.json',r)
plan=json.loads((out.with_name('kitchen20_v3_rewrite_20261110_v5')/'experiment_plan.json').read_text());plan.update(revision=r['selected_version'],parent_revision='rgbd-v3-circular-navigation-dev-v5',scope=r['pre_native_revision'],source_files=len(hashes),required_test_cases=len(expected),gpu_pairs=[dict(native=0,semantic=1)],current_scene_selection_sha256=sha(root/'classroom_scene/current_evaluation.json'))
write(out/'experiment_plan.json',plan)
print(json.dumps(dict(source_files=len(hashes),required_tests=len(expected),focused_tests=len(tests),modified=r['modified_parent_paths'])))
