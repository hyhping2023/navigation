"""Explicit Sim 6.2 execution entry for a prepared and fully checked v26 job."""
import sys
from pathlib import Path
import importlib.util

if __name__=='__main__':
    sys.dont_write_bytecode=True
    spec=importlib.util.spec_from_file_location('view_refresh_candidate',Path(__file__).with_name('run.py'))
    candidate=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=candidate;spec.loader.exec_module(candidate)
    adapter=candidate.load_compat('entry')
    adapter.main(job_validator=lambda job:adapter.validate_job(job,candidate))
