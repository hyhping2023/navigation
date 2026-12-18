"""Explicit Isaac Lab 3 / Sim 6.2 entrance for prepared, frozen V17 jobs.

Run with the Sim 6.2 environment's Python, after preparing a new output folder
and starting the configured Lab 3 camera and frozen semantic services.
"""
import importlib.util
from pathlib import Path
import sys


if __name__=='__main__':
    sys.dont_write_bytecode=True
    path=Path(__file__).resolve().parents[1]/'compat/isaaclab3_sim62/entry.py'
    spec=importlib.util.spec_from_file_location('frozen_v17_sim62_entry',path)
    adapter=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    adapter.main()
