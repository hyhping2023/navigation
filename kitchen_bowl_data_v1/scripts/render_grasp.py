"""Render the held PhysX snapshot using the project's fixed-pose review renderer."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
from render_preview import render

frame = json.loads((ROOT / "layout.json").read_text())["coordinate_frame"]


def world(xyz):
    x, y, z = xyz
    return tuple(frame["origin_world_m"][i] + frame["ex"][i] * x + frame["ey"][i] * y + (z if i == 2 else 0) for i in range(3))


if __name__ == "__main__":
    receipt = json.loads((ROOT / "validation/fridge_opening.json").read_text())
    scene = ROOT / receipt["held_static_pose"]
    output = ROOT / "review"
    # Camera offsets follow the selected fridge origin in kitchen coordinates.
    fx,fy,fz = receipt["fridge_origin_layout_m"]
    def at(x,y,z): return world((fx+x,fy+y,fz+z))
    views = {
        "fridge-grasp": (at(-.72,1.295,.88), at(-.05,.455,.15)),
        "fridge-grasp-side": (at(.90,1.155,.84), at(-.06,.435,.14)),
    }
    if "--prep" in sys.argv:
        sys.argv.remove("--prep")
        scene = ROOT / "validation/prep_held_pose.usda"
        output = ROOT / "review/prep_access"
        views = {
            "held": (world((2.01,1.22,1.30)), world((1.42,.997,.849))),
            "front": (world((1.38,1.70,1.45)), world((1.42,.995,.836))),
        }
    render(scene, output, views)
