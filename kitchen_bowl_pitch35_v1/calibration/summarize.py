"""Convert measured fixture controls into a private scorer fragment with explicit limits."""

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

DOOR = "/World/KitchenFrame/KitchenCorner/Workstations/MiniFridge/Asset/door/Colliders/"
BAR = DOOR + "Collider_91"


def load_control(path):
    with gzip.open(path, "rt") as stream:
        frames = [json.loads(line) for line in stream]
    if [f["tick"] for f in frames] != list(range(181)):
        raise ValueError("Incomplete 60 Hz control")
    return frames


def evidence(frames):
    grouped = defaultdict(lambda: defaultdict(list))
    for f in frames:
        for c in f["contacts"]:
            for i, (a, b) in enumerate([("a", "b"), ("b", "a")]):
                for name in f["objects"]:
                    if "/Props/" + name + "/" in c[a]:
                        grouped[name][c[b]].append(
                            (
                                f["tick"],
                                c["impulse"],
                                c["separation_m"],
                                c["normal"][2] * (-1 if i else 1),
                                *c["point"],
                            )
                        )
    result = {}
    for name, entities in grouped.items():
        part = {}
        for path, rows in entities.items():
            ar = np.asarray(rows, dtype=float)
            if not np.isfinite(ar).all():
                raise ValueError("Missing signed-separation or nonfinite point")
            real = ar[(ar[:, 1] > 1e-8) & (ar[:, 2] <= 0.0005)]
            loads = []
            for t in np.unique(real[:, 0]):
                loads.append(float(real[real[:, 0] == t, 1].sum()))
            manifold_ticks = 0
            for tick in np.unique(ar[:, 0]):
                pts = ar[ar[:, 0] == tick]
                if pts[:, 2].min() <= 0.0005 and pts[:, 1].max() > 1e-8:
                    manifold_ticks += 1
            part[path] = dict(
                loaded_near_manifold_ticks=manifold_ticks,
                tick_range=[int(ar[:, 0].min()), int(ar[:, 0].max())],
                ticks=len(np.unique(ar[:, 0])),
                loaded_close_ticks=len(loads),
                peak_impulse_Ns=float(ar[:, 1].max()),
                separation_m=[float(ar[:, 2].min()), float(ar[:, 2].max())],
                loaded_points_bounds_xyz=(
                    None
                    if not len(real)
                    else [real[:, 4:7].min(0).tolist(), real[:, 4:7].max(0).tolist()]
                ),
                max_loaded_normal_z=None if not len(real) else float(real[:, 3].max()),
            )
        result[name] = dict(terminal=frames[-1]["objects"][name], pairs=part)
    return result


def qualify(survey, frames):
    observed = evidence(frames)
    pair = lambda n, p: observed[n]["pairs"][p]
    shelf_body = "/World/KitchenFrame/KitchenCorner/Workstations/Sink/Asset/Sink054_Body001"
    funnel = shelf_body.rsplit("/", 1)[0] + "/Sink054_Funnel001"
    center = pair("Cup_A2", funnel)
    if center["loaded_near_manifold_ticks"] < 60 or observed["Cup_A2"]["terminal"]["speed_m_s"] >= 0.02:
        raise ValueError("Missing stable drain control")
    other = observed["Cup_A1"]
    if other["terminal"]["xyz"][2] >= 0.2 or shelf_body in other["pairs"]:
        raise ValueError(
            "Unexpected second basin-floor control; review fixture before changing qualification"
        )
    gap = pair("CalGap", "/World/KitchenFrame/CalGapPedestal")
    load = pair("CalLoaded", "/World/KitchenFrame/CalLoadedPedestal")
    if not (
        0.0015 < gap["separation_m"][0]
        and gap["separation_m"][1] < 0.0025
        and gap["peak_impulse_Ns"] < 1e-8
        and load["loaded_close_ticks"] >= 60
    ):
        raise ValueError("Failed separation/load controls")
    bar = observed.get("CalHandle", {}).get("pairs", {}).get(BAR, {})
    panel = observed["CalPanel"]["pairs"]
    panel_ok = any(p.startswith(DOOR) and q["loaded_close_ticks"] >= 60 for p, q in panel.items())
    handle_ok = bar.get("loaded_close_ticks", 0) > 0 and BAR not in panel and panel_ok
    values = dict(
        front_y=survey["front_y"],
        fridge_cavity=survey["fridge_cavity"],
        handle_shape_verified=handle_ok,
        basin_bottom_verified=False,
    )
    if handle_ok:
        values["collider_ids"] = {BAR: "FridgeDoor.handle"}
    bound = survey["source_sha256"]
    return {
        "schema": "kitchen-fixture-calibration-v1",
        "asset_sha256": {"scene/workstations.usda": bound["kitchen_design_v1/scene/workstations.usda"]},
        "values": values,
        "source_dependencies_sha256": bound,
        "provenance": {
            "reference_only": True,
            "mesh_survey": "mesh_survey.json",
            "reference_evidence": "fixture_evidence.json",
            "shelf_top_z_m": survey["shelf_top"],
            "passive_hinge_kitchen_xyz": survey["hinge_point"],
            "handle": "Only the physically located grip bar can receive the handle label. The two mounting posts are excluded.",
            "clear_angle": "No calibrated hand-plus-bottle passage. The open-angle key is withheld.",
            "sink": "One drain insert supports the central cup. The second ordinary floor site and rim-side control fell through. Full basin scoring stays disabled.",
        },
    }, observed


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--survey", required=True, type=Path)
    p.add_argument("--control", required=True, type=Path)
    p.add_argument("--out-dir", type=Path, required=True)
    a = p.parse_args()
    frames = load_control(a.control)
    r, detail = qualify(json.loads(a.survey.read_text()), frames)
    a.out_dir.mkdir(exist_ok=True, parents=True)

    def write(name, data):
        (a.out_dir / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")

    write(
        "fixture_evidence.json",
        dict(
            control=a.control.parent.name,
            raw_sha256=hashlib.sha256(a.control.read_bytes()).hexdigest(),
            hz=60,
            ticks=len(frames),
            controls=detail,
            classification_check="loaded_close_ticks: same point has impulse >1e-8 N s and separation <=0.5 mm; loaded_near_manifold_ticks: both tests hold for one shape pair and tick (points may differ). Includes retained sleeping contacts.",
        ),
    )
    write("fixtures.json", r)
