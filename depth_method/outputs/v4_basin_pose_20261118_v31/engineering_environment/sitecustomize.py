"""Explicit engineering-measurement setting; never injected into navigation."""
import gc,os
if os.environ.get('NAV_ENGINEERING_DISABLE_AUTO_CYCLIC_GC')=='1':
    gc.disable()
