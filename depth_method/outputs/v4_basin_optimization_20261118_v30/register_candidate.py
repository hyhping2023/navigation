import hashlib,json,xml.etree.ElementTree as ET
from pathlib import Path
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
C=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v30';P=C.with_name('rgbd-v4-target-centered-v29')
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
cases=list(ET.parse(OUT/'targeted_01.xml').getroot().iter('testcase'))
assert len(cases)==6 and all(len(c)==0 for c in cases)
new={'depth_method/config/femto_depth_v4_target_centered_v30.json',
    'depth_method/rgbd_v4/basin_acquisition_config.py','depth_method/rgbd_v4/basin_acquisition_policy.py'}
old=read(P/'source_sha256.json');hashes={n:sha(C/'source'/n) for n in sorted(set(old)|new)}
expected=read(P/'expected_test_cases.json')+[['depth_method.tests.test_v4_basin_acquisition',t.attrib['name']] for t in cases]
write(C/'source_sha256.json',hashes);write(C/'expected_test_cases.json',sorted(expected))
release=read(P/'release.json');changed=[n for n in old if old[n]!=hashes[n]]
release.update(selected_version='rgbd-v4-target-centered-dev-v30',policy_revision='rgbd-v4-target-centered-dev-v30',
    source_manifest_sha256=sha(C/'source_sha256.json'),entry_sha256=sha(C/'run.py'),sim62_entry_sha256=sha(C/'run_sim62.py'),
    parent_source_manifest_sha256=sha(P/'source_sha256.json'),expected_test_cases_sha256=sha(C/'expected_test_cases.json'),
    frozen_source_files=len(hashes),expected_engineering_tests=len(expected),modified_parent_source_files=len(changed),
    added_parent_source_files=len(new),modified_parent_paths=changed,added_parent_paths=sorted(new),
    pre_native_revision='basin_stopped_first_acquisition',new_numeric_tuning_parameters=0)
release['basin_contract']['stop_for_first_metric_pair']=True
write(C/'release.json',release)
(C/'README.md').write_text('Independent v30 basin acquisition repair; explicit entry, default v17 unchanged.\n'
    'Before a formal basin target exists, a fresh complete metric observation stops exploration and clears the obsolete bearing route.\n'
    'The existing stopped pair then creates the target, followed by normal radial observation and front-free approach.\n'
    'No new numerical parameters; original collision, early brakes, localization, range and basin arrival contracts remain.\n')
assert all(sha(C/'tests'/p.name)==sha(p) for p in (P/'tests').glob('test_*.py'))
assert all(sha(ROOT/n)==h for n,h in read(OUT/'protected_before.json').items())
write(OUT/'registration.json',dict(sources=len(hashes),tests=len(expected),changed=changed,added=sorted(new),
    parent_tests_byte_identical=True,parent_candidate_unchanged=True,navigation_runs=0))
print(json.dumps(dict(sources=len(hashes),tests=len(expected))))
