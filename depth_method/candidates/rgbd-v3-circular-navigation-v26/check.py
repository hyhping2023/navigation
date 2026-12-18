"""Run the entire original v18 engineering suite against the frozen release.

Local staging avoids shared-filesystem import jitter, without editing tests,
runtime sources or thresholds. Supplemental entry scripts and historical test
fixtures are recorded separately and never replace a frozen runtime file.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[3]
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    release=Path(__file__).resolve().parent
    test_source=root/'depth_method/outputs/depth_v2final/evidence/v18/run_01/engineering_test_source'
    local=Path(tempfile.mkdtemp(prefix='kitchen20-frozen-checks-'))
    shutil.copytree(release/'source',local,symlinks=True,dirs_exist_ok=True)
    hashes=json.loads((release/'source_sha256.json').read_text())
    test_hashes=json.loads(test_source.with_name('engineering_test_source_sha256.json').read_text())
    assert all(sha(test_source/name)==digest for name,digest in test_hashes.items())
    shutil.copytree(test_source,local/'depth_method/tests')
    extra_hashes={p.name:sha(p) for p in (release/'tests').glob('test_*.py')}
    for name in extra_hashes:
        assert not (local/'depth_method/tests'/name).exists()
        shutil.copy2(release/'tests'/name,local/'depth_method/tests'/name)
    support=[]
    for directory in ['depth_method/scripts','our_method/config','depth_method/designs']:
        (local/directory).mkdir(parents=True,exist_ok=True)
        for path in (root/directory).glob('*'):
            target=local/directory/path.name
            if path.is_file() and path.suffix in ['.py','.json'] and not target.exists():
                shutil.copy2(path,target);support.append(path)
    (local/'our_method/docs').symlink_to(root/'our_method/docs',target_is_directory=True)
    (local/'classroom_scene').symlink_to(root/'classroom_scene',target_is_directory=True)
    fixture=root/'depth_method/tests/fixtures/frozen_unscoped_stage2_body.py'
    fixture_target=local/'depth_method/outputs/nav3d_repair_v5_20261031_round31_v2/frozen_source/depth_method/femto_dev/stage2_body.py'
    fixture_target.parent.mkdir(parents=True);shutil.copy2(fixture,fixture_target);support.append(fixture)
    assert all(sha(local/name)==digest for name,digest in hashes.items())
    # Inherit one package's least busy physical cores, excluding SMT siblings.
    allowed=os.sched_getaffinity(0)
    def sample():
        result={}
        for line in Path('/proc/stat').read_text().splitlines():
            fields=line.split()
            if fields and fields[0][3:].isdigit():
                v=list(map(int,fields[1:]));result[int(fields[0][3:])]=(sum(v[:8]),v[3]+v[4])
        return result
    first=sample();time.sleep(1);second=sample()
    busy={n:1-(second[n][1]-first[n][1])/max(1,second[n][0]-first[n][0]) for n in allowed}
    packages={}
    for n in allowed:
        base=Path(f'/sys/devices/system/cpu/cpu{n}/topology')
        package=int((base/'physical_package_id').read_text());core=int((base/'core_id').read_text())
        packages.setdefault(package,{}).setdefault(core,[]).append(n)
    options=[]
    for package,cores in packages.items():
        selected=sorted((min(group,key=busy.get) for group in cores.values()),key=busy.get)[:8]
        if len(selected)==8:options.append((sum(busy[n] for n in selected),package,selected))
    _,package,cpus=min(options);os.sched_setaffinity(0,cpus)
    write(out/'execution_environment.json',dict(local_workspace=str(local),cpu_affinity=cpus,
        physical_package=package,busy_fraction={str(n):busy[n] for n in cpus},
        full_original_v18_suite=True,original_test_files=len(test_hashes),test_filters=[],
        frozen_source_sha256=hashes,test_source_sha256=test_hashes,
        supplemental_source_sha256={str(p.relative_to(root)):sha(p) for p in support},
        tests_edited=False,additional_test_files=len(extra_hashes),additional_test_sha256=extra_hashes,thresholds_changed=False,real_time_accepted=False))
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
        PYTHONDONTWRITEBYTECODE='1',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',
        PYTHONPATH=os.pathsep.join([str(local/'depth_method'),str(local/'our_method')]))
    command=[str(root/'our_method/.venv/bin/python'),'-m','pytest',str(local/'depth_method/tests'),'-q',
        '--disable-warnings','--junitxml='+str(out/'engineering_tests.xml')]
    write(out/'command.json',dict(command=command,cwd=str(local)))
    with (out/'engineering_tests.log').open('w') as log:
        result=subprocess.run(command,cwd=local,env=env,stdout=log,stderr=subprocess.STDOUT)
    assert all(sha(local/name)==digest for name,digest in hashes.items())
    assert all(sha(local/'depth_method/tests'/name)==digest for name,digest in test_hashes.items())
    path=local/'depth_method/scripts/run_nav3d_development.py'
    spec=importlib.util.spec_from_file_location('frozen_strict_gate',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    gate=module.engineering_gate(ET.parse(out/'engineering_tests.xml').getroot(),result.returncode,'all_checks')
    gate.update(release_manifest_sha256=sha(release/'release.json'),source_sha256=hashes,
        test_source_sha256=test_hashes,original_frozen_v18_suite=True,original_tests_or_thresholds_changed=False,additional_test_sha256=extra_hashes,
        execution_environment_sha256=sha(out/'execution_environment.json'))
    write(out/'complete_all_checks_gate.json',gate)
    sys_path=str(release/'source/depth_method/scripts')
    import sys
    sys.path.insert(0,sys_path)
    from synchronous_navigation_gate import partition
    expected=json.loads((release/'expected_test_cases.json').read_text())
    selected=partition(ET.parse(out/'engineering_tests.xml').getroot(),result.returncode,expected)
    selected.update(release_manifest_sha256=sha(release/'release.json'),source_sha256=hashes,
        test_source_sha256=test_hashes,original_frozen_v18_suite=True,
        additional_test_sha256=extra_hashes,execution_environment_sha256=sha(out/'execution_environment.json'),
        engineering_xml_sha256=sha(out/'engineering_tests.xml'),
        expected_test_cases_sha256=sha(release/'expected_test_cases.json'))
    gate=selected
    write(out/'engineering_gate.json',gate)
    assert all(sha(local/'depth_method/tests'/name)==digest for name,digest in extra_hashes.items())
    print(json.dumps({k:v for k,v in gate.items() if k not in ['source_sha256','test_source_sha256','blocking_failures','nonblocking_failures']}),flush=True)


if __name__=='__main__':main()
