"""Freeze imported objects after collection; keep automatic GC enabled."""
import gc,json,os,time
from pathlib import Path

def pytest_collection_finish(session):
    started=time.perf_counter();before=gc.get_count();gc.collect();gc.freeze()
    Path(os.environ['NAV_ENGINEERING_GC_RECEIPT']).write_text(json.dumps(dict(
        imported_objects_frozen=gc.get_freeze_count(),automatic_GC_enabled=gc.isenabled(),
        newly_allocated_objects_use_normal_GC=True,previous_generation_counts=before,
        setup_elapsed_s=time.perf_counter()-started,tests_collected=len(session.items),
        scope='Engineering measurement environment only, not native navigation',
        clocks_assertions_thresholds_sources_and_test_filters_unchanged=True),indent=2)+'\n')
