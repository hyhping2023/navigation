"""Test the actual native snapshot and loading in a conflicting host namespace."""
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import types
from unittest.mock import patch
import pytest
from rgbd_v3 import configuration
ROOT=Path(configuration.__file__).parents[2]


def load(name):
    p=ROOT/'depth_method/scripts'/name
    spec=importlib.util.spec_from_file_location('isolated_'+p.stem,p)
    module=importlib.util.module_from_spec(spec)
    with patch('builtins._femto_native_startup_started',True,create=True):
        spec.loader.exec_module(module)
    return module


def test_native_snapshot_contains_new_budget_dependency(tmp_path,monkeypatch):
    launcher=load('launch_femto_nav3d.py')
    registration=tmp_path/'our_method/docs/v8final_registration_20261029/before_manifest.json'
    registration.parent.mkdir(parents=True);registration.write_text(json.dumps(dict(frozen_runtime_source_sha256={})))
    monkeypatch.setattr(launcher,'ROOT',tmp_path)
    paths=launcher.native_snapshot_paths(ROOT)
    helper=ROOT/'depth_method/scripts/navigation_budget_contract.py'
    assert helper in paths and helper.is_file()
    dest=tmp_path/'native_snapshot'
    for p in paths:
        if p.name in ['run_femto_nav3d_native.py','navigation_budget_contract.py']:
            q=dest/p.relative_to(ROOT);q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
    native=load('run_femto_nav3d_native.py')
    assert native.load_budget_contract(dest/'depth_method').session_end_time_code(21600.,240.,120.)==29400.


def test_native_loading_ignores_foreign_scripts_package(monkeypatch):
    native=load('run_femto_nav3d_native.py')
    monkeypatch.setitem(sys.modules,'scripts',types.ModuleType('scripts'))
    fake=types.ModuleType('scripts.navigation_budget_contract')
    fake.session_end_time_code=lambda *args: 0
    monkeypatch.setitem(sys.modules,'scripts.navigation_budget_contract',fake)
    assert native.load_budget_contract(ROOT/'depth_method').session_end_time_code(21600.,240.,120.)==29400.


def test_native_missing_frozen_helper_fails_closed(tmp_path):
    native=load('run_femto_nav3d_native.py')
    with pytest.raises(FileNotFoundError):native.load_budget_contract(tmp_path)
