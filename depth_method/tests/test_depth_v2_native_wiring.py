"""Native launch selects the exact frozen candidate, without profile fallback."""
from pathlib import Path
import hashlib
import importlib.util
import pytest
from femto_dev.stage2_nav3d import load_job_navigation_config

ROOT=Path(__file__).resolve().parents[2]
PROFILE='rgbd-v2-two-plane-task-dev-v2'
NAME='femto_depth_v2_two_plane_task_v2.json'
spec=importlib.util.spec_from_file_location('two_plane_native_launcher',ROOT/'depth_method/scripts/launch_femto_nav3d.py')
launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)


def test_native_snapshot_can_load_the_frozen_ray_raster(tmp_path):
    import shutil
    import subprocess
    import sys
    # Exercise the packaged runtime in an isolated import. An omitted C source
    # previously failed at startup before the NumPy fallback could be selected.
    selected=[p for p in launcher.native_snapshot_paths(ROOT)
              if p.name in ('ray_raster.c','ray_raster_native.py')]
    for source in selected:
        shutil.copy2(source,tmp_path/source.name)
    result=subprocess.run([sys.executable,'-c',
        'import ray_raster_native as r; p=r.prepare(); assert p["source_sha256"]; '
        'assert p["backend"] in ("compiled_exact_row_intersections","numpy_exact_row_intersections")'],
        cwd=tmp_path,capture_output=True,text=True,timeout=40)
    assert result.returncode==0,result.stdout+result.stderr


def test_frozen_candidate_reaches_runtime_config_without_old_default():
    name,path=launcher.resolve_navigation_profile(ROOT,PROFILE,NAME)
    job=dict(goal_profile=PROFILE,nav3d_config_file=name,
        nav3d_config_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    c=load_job_navigation_config(ROOT/'depth_method',job)
    nav=c['development']['stage2_navigation']
    assert nav['revision']==PROFILE and nav['depth_v2']['backend_mode']=='two_plane'
    assert nav['search']['direct_task_pose_connection'] and nav['task_goal_reporting']


@pytest.mark.parametrize('profile,name',[
    (PROFILE,None),(PROFILE,'../config/'+NAME),(PROFILE,'/tmp/'+NAME),
    ('rgbd-stage2-nav3d-v5',NAME),(PROFILE,'femto_depth_v2_two_plane_v1.json')])
def test_ambiguous_or_mismatched_profile_is_rejected_before_launch(profile,name):
    with pytest.raises(ValueError):launcher.resolve_navigation_profile(ROOT,profile,name)


def test_old_default_profile_resolution_preserved():
    name,_=launcher.resolve_navigation_profile(ROOT,'rgbd-stage2-nav3d-v5',None)
    assert name=='femto_stage2_nav3d_v5.json'
