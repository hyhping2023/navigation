"""Execute the existing fridge control without writing to the protected kitchen."""
import json
import runpy
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out = Path(sys.argv.pop(1))
sys.dont_write_bytecode = True
script = root.parent / "kitchen_design_v1/scripts/physics_smoke.py"
scope = runpy.run_path(str(script), run_name="bench_control")
scope["main"].__globals__["OUT"] = out
scope["main"]()
