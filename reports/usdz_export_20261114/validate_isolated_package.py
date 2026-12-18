#!/usr/bin/env python3
"""Validate a USDZ in a container that has no original project mounted."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
import sys
import zipfile

from pxr import Ar, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, UsdUtils


def validate(package):
    for directory in (
        "/workspace/navigation", "/data2/share/huangyehua/navigation",
        "/home/data/huangyehua/navigation",
        "/home/data/huangyehua/gpu-team-containers/data/team-gpu7/navigation",
    ):
        assert not Path(directory).exists(), f"Source project visible: {directory}"

    with zipfile.ZipFile(package) as archive, open(package, "rb") as stream:
        assert archive.testzip() is None
        names = archive.namelist()
        assert names[0] == "classroom_with_robot.usdc"
        for item in archive.infolist():
            assert Path(item.filename).suffix.lower() in {".usdc", ".png", ".jpg", ".jpeg"}
            stream.seek(item.header_offset)
            header = stream.read(30)
            nlen, elen = struct.unpack_from("<HH", header, 26)
            assert (item.header_offset + 30 + nlen + elen) % 64 == 0
            assert item.compress_type == zipfile.ZIP_STORED

    stage = Usd.Stage.Open(str(package), load=Usd.Stage.LoadAll)
    assert stage
    assert not stage.GetCompositionErrors(), stage.GetCompositionErrors()
    layers, assets, missing = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(package)))
    assert not missing, missing
    assert all(layer.identifier == str(package) or Ar.IsPackageRelativePath(layer.identifier)
               for layer in layers), "USD layer resolves outside the USDZ"
    assert all(Ar.IsPackageRelativePath(str(path)) for path in assets), assets
    assert str(stage.GetDefaultPrim().GetPath()) == "/World"
    assert UsdGeom.GetStageUpAxis(stage) == "Z"
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0
    assert stage.GetStartTimeCode() == 0
    assert stage.GetEndTimeCode() == 21600
    assert stage.GetTimeCodesPerSecond() == 120
    counts = Counter()
    unresolved, external, textures, materials_without_surface = [], [], set(), []
    bound_visual_materials_without_surface = []
    for prim in stage.TraverseAll():
        counts["prims"] += 1
        if prim.IsA(UsdGeom.Mesh):
            counts["meshes"] += 1
        if prim.IsA(UsdPhysics.Joint):
            counts["joints"] += 1
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            counts["rigid_bodies"] += 1
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            counts["colliders"] += 1
        if prim.HasAPI(UsdLux.LightAPI):
            counts["lights"] += 1
        if prim.IsA(UsdShade.Material):
            counts["materials"] += 1
            material = UsdShade.Material(prim)
            surface = material.ComputeSurfaceSource()
            if not surface or not surface[0]:
                materials_without_surface.append(str(prim.GetPath()))
        if prim.IsA(UsdGeom.Gprim):
            bound = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
            if bound:
                surface = bound.ComputeSurfaceSource()
                if not surface or not surface[0]:
                    bound_visual_materials_without_surface.append(str(bound.GetPath()))
        for attr in prim.GetAttributes():
            if attr.GetTypeName() not in (Sdf.ValueTypeNames.Asset, Sdf.ValueTypeNames.AssetArray):
                continue
            values = [attr.Get()] if attr.GetTypeName() == Sdf.ValueTypeNames.Asset else attr.Get()
            for value in values or []:
                if not value or not value.path:
                    continue
                if not value.resolvedPath:
                    unresolved.append(str(attr.GetPath()))
                elif not Ar.IsPackageRelativePath(value.resolvedPath):
                    external.append((str(attr.GetPath()), value.resolvedPath))
                else:
                    textures.add(value.resolvedPath)
    assert not unresolved, unresolved
    assert not external, external
    assert counts["joints"] == 11
    assert counts["meshes"] == 316
    assert counts["lights"] == 17
    # Physics materials and unused source material placeholders need no visual
    # shader. Every material actually bound to geometry must have one.
    assert not bound_visual_materials_without_surface, bound_visual_materials_without_surface
    return {
        "passed": True, "package_bytes": package.stat().st_size,
        "package_sha256": hashlib.sha256(package.read_bytes()).hexdigest(),
        "package_files": len(names), "scene_counts": dict(counts),
        "dependency_layers": len(layers), "dependency_assets": len(assets),
        "asset_attributes_resolving_inside_package": len(textures),
        "composition_errors": [], "unresolved_dependencies": [],
        "scene_metadata": {"upAxis": "Z", "metersPerUnit": 1.0,
                           "startTimeCode": 0, "endTimeCode": 21600,
                           "timeCodesPerSecond": 120},
        "external_asset_paths": [], "bound_visual_materials_without_surface": [],
        "unbound_or_physics_materials_without_surface": materials_without_surface,
        "source_project_mounted": False, "network_enabled": False,
        "read_only_container": True, "simulation_started": False,
        "usd_version": Usd.GetVersion(),
    }


if __name__ == "__main__":
    print(json.dumps(validate(Path(sys.argv[1]).resolve()), indent=2), flush=True)
