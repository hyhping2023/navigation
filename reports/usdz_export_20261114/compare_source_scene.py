#!/usr/bin/env python3
"""Compare the USDZ to the source scene, normalizing only retired asset paths."""

import json
import hashlib
import os
from pathlib import Path

from pxr import Ar, Sdf, Usd, UsdShade

from export_complete_scene import (
    ENTRY, USD_SUFFIXES, resolve_source, sha256, snapshot, write_json,
)


root = Path("/workspace/navigation")
report = root / "reports/usdz_export_20261114"
receipt = json.loads((report / "receipt.json").read_text())
sources = receipt["source_inventory"]
audit = report / "source_reference"
audit.mkdir(exist_ok=True)
mapping = {
    root / rel: audit / Path(rel).with_suffix(".usdc")
    for rel in sources if Path(rel).suffix.lower() in USD_SUFFIXES
}
for path, target in sorted(mapping.items()):
    original = Sdf.Layer.FindOrOpen(str(path))
    clone = Sdf.Layer.CreateAnonymous()
    clone.TransferContent(original)

    def normalize(authored):
        if not authored:
            return authored
        dep = resolve_source(root, original, authored)
        if dep in mapping:
            return os.path.relpath(mapping[dep], target.parent)
        if dep.is_file():
            return str(dep)
        assert dep.suffix.lower() == ".mdl", dep
        return authored

    from pxr import UsdUtils
    UsdUtils.ModifyAssetPaths(clone, normalize)
    target.parent.mkdir(parents=True, exist_ok=True)
    assert clone.Export(str(target)), target

source_stage = Usd.Stage.Open(str(mapping[root / ENTRY]), load=Usd.Stage.LoadAll)
assert not source_stage.GetCompositionErrors(), source_stage.GetCompositionErrors()
source = snapshot(source_stage)
write_json(report / "source_scene_snapshot.json", source)
package_path = root / receipt["output"]
package_stage = Usd.Stage.Open(str(package_path), load=Usd.Stage.LoadAll)
packaged = snapshot(package_stage)

differences = {
    "source_only_prims": sorted(set(source["prims"]) - set(packaged["prims"])),
    "package_only_prims": sorted(set(packaged["prims"]) - set(source["prims"])),
    "changed_prims": {
        path: {"source": source["prims"][path], "package": packaged["prims"][path]}
        for path in source["prims"].keys() & packaged["prims"].keys()
        if source["prims"][path] != packaged["prims"][path]
    },
}
if any(differences.values()):
    write_json(report / "source_comparison_differences.json", differences)
    print(json.dumps(differences, ensure_ascii=False), flush=True)

assert source["prims"] == packaged["prims"], "Non-material prims changed"
assert source["properties"] == packaged["properties"], "Geometry or physical properties changed"
assert source["materials"] == packaged["materials"], "Original material missing"
scene_counts = ("meshes", "joints", "colliders", "rigid_bodies", "lights", "materials")
assert all(source["counts"][key] == packaged["counts"][key] for key in scene_counts)
metadata_keys = ("upAxis", "metersPerUnit", "startTimeCode", "endTimeCode",
                 "timeCodesPerSecond", "framesPerSecond", "kilogramsPerUnit")
metadata = {key: source_stage.GetMetadata(key) for key in metadata_keys}
assert all(value == package_stage.GetMetadata(key) for key, value in metadata.items())
assert all(sha256(root / rel) == data["sha256"] for rel, data in sources.items())

texture_comparisons = []
for prim in source_stage.TraverseAll():
    if not prim.IsA(UsdShade.Material):
        continue
    material = UsdShade.Material(prim)
    surface = material.ComputeSurfaceSource()
    if surface and surface[0]:
        continue
    mdl = material.ComputeSurfaceSource("mdl")
    if not mdl or not mdl[0]:
        continue
    for input_name, child in (("diffuse_texture", "BaseColor"),
                              ("normalmap_texture", "Normal")):
        source_input = mdl[0].GetInput(input_name)
        if not source_input:
            continue
        value = source_input.Get()
        if not value or not value.path:
            continue
        packaged_value = package_stage.GetPrimAtPath(
            prim.GetPath().AppendChild("Portable" + child)
        ).GetAttribute("inputs:file").Get()
        assert value.resolvedPath and packaged_value.resolvedPath
        asset = Ar.GetResolver().OpenAsset(Ar.ResolvedPath(packaged_value.resolvedPath))
        assert asset
        original_hash = sha256(value.resolvedPath)
        assert hashlib.sha256(asset.GetBuffer()).hexdigest() == original_hash
        texture_comparisons.append({"material": str(prim.GetPath()), "input": input_name,
                                    "source_texture": value.resolvedPath,
                                    "sha256": original_hash, "identical": True})
assert len(texture_comparisons) == 5, texture_comparisons

result = {
    "passed": True,
    "source_scene_counts": source["counts"],
    "package_scene_counts": packaged["counts"],
    "non_material_prims_identical": len(source["prims"]),
    "non_material_properties_identical": len(source["properties"]),
    "all_original_materials_retained": True,
    "all_geometry_transforms_joints_physics_lights_and_sensors_unchanged": True,
    "scene_metadata_unchanged": metadata,
    "all_source_files_unchanged": len(sources),
    "composed_mdl_material_texture_inputs_preserved": texture_comparisons,
    "documented_change": "Three MDL-only materials translated to UsdPreviewSurface; "
                         "two existing PreviewSurface materials retain their universal networks.",
    "simulation_started": False,
}
write_json(report / "source_scene_comparison.json", result)
receipt["source_scene_comparison"] = result
write_json(report / "receipt.json", receipt)
print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
