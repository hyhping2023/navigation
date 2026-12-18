#!/usr/bin/env python3
"""Export the registered classroom and robot without changing source assets.

Run with an OpenUSD Python interpreter. This only reads the project assets and
writes a new export and its audit files. It never starts a simulation.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import zipfile

from pxr import Ar, Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, UsdUtils


USD_SUFFIXES = {".usd", ".usda", ".usdc"}
SOURCE_ALIASES = (
    "/data2/share/huangyehua/navigation",
    "/home/data/huangyehua/navigation",
    "/home/data/huangyehua/gpu-team-containers/data/team-gpu7/navigation",
    "/workspace/navigation",
)
ENTRY = Path("classroom_scene/maps/scanned_kitchen_v1/navigation.usda")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def asset_paths(layer):
    result = set()
    clone = Sdf.Layer.CreateAnonymous()
    clone.TransferContent(layer)

    def record(value):
        if value:
            result.add(value)
        return value

    UsdUtils.ModifyAssetPaths(clone, record)
    return sorted(result)


def resolve_source(root, layer, authored):
    for alias in SOURCE_ALIASES:
        if authored.startswith(alias + "/"):
            return (root / authored[len(alias) + 1:]).resolve()
    if "://" in authored or Ar.IsPackageRelativePath(authored):
        raise ValueError(f"Unexpected external resource: {authored}")
    result = Path(Sdf.ComputeAssetPathRelativeToLayer(layer, authored))
    if not result.is_absolute():
        result = Path(layer.realPath).parent / result
    return result.resolve()


def prim_specs(layer):
    result = []

    def visit(path):
        obj = layer.GetObjectAtPath(path)
        if isinstance(obj, Sdf.PrimSpec):
            result.append(obj)

    layer.Traverse(Sdf.Path.absoluteRootPath, visit)
    return result


def new_prim(layer, path, type_name):
    prim = Sdf.CreatePrimInLayer(layer, path)
    prim.specifier = Sdf.SpecifierDef
    prim.typeName = type_name
    return prim


def attribute(prim, name, type_name, default=None, connect=None, uniform=False):
    attr = Sdf.AttributeSpec(
        prim, name, type_name,
        Sdf.VariabilityUniform if uniform else Sdf.VariabilityVarying,
    )
    if default is not None:
        attr.default = default
    if connect is not None:
        attr.connectionPathList.explicitItems = [connect]
    return attr


def portable_materials(layer):
    """Keep existing PreviewSurface networks; translate three MDL-only ones.

    MDL files are not permitted USDZ file types. Universal materials replace
    these renderer-specific networks only in the exported copies.
    """
    changes = []
    mdl_shaders = [
        p for p in prim_specs(layer)
        if "info:mdl:sourceAsset" in p.attributes
    ]
    for shader in mdl_shaders:
        material = layer.GetPrimAtPath(shader.path.GetParentPath())
        assert material.typeName == "Material", shader.path
        surface = material.attributes.get("outputs:surface")
        existing = bool(surface and surface.connectionPathList.GetAppliedItems())
        shader_values = {
            name: spec.default for name, spec in shader.attributes.items()
            if name.startswith("inputs:")
        }
        if not existing:
            base = material.path
            surface_prim = new_prim(layer, base.AppendChild("PortableSurface"), "Shader")
            attribute(surface_prim, "info:id", Sdf.ValueTypeNames.Token,
                      "UsdPreviewSurface", uniform=True)
            attribute(surface_prim, "outputs:surface", Sdf.ValueTypeNames.Token)
            attribute(material, "outputs:surface", Sdf.ValueTypeNames.Token,
                      connect=surface_prim.path.AppendProperty("outputs:surface"))
            constants = (
                ("diffuseColor", "diffuse_color_constant", Sdf.ValueTypeNames.Color3f,
                 Gf.Vec3f(0.2)),
                ("roughness", "reflection_roughness_constant", Sdf.ValueTypeNames.Float, 0.5),
                ("metallic", "metallic_constant", Sdf.ValueTypeNames.Float, 0.0),
                ("opacity", "opacity_constant", Sdf.ValueTypeNames.Float, 1.0),
                ("ior", "ior_constant", Sdf.ValueTypeNames.Float, 1.5),
            )
            for name, source_name, value_type, fallback in constants:
                value = shader_values.get("inputs:" + source_name)
                attribute(surface_prim, "inputs:" + name, value_type,
                          fallback if value is None else value)
            reader = new_prim(layer, base.AppendChild("PortableUV"), "Shader")
            attribute(reader, "info:id", Sdf.ValueTypeNames.Token,
                      "UsdPrimvarReader_float2", uniform=True)
            attribute(reader, "inputs:varname", Sdf.ValueTypeNames.Token, "st")
            attribute(reader, "outputs:result", Sdf.ValueTypeNames.Float2)
            textures = (
                ("diffuse_texture", "BaseColor", "diffuseColor", "sRGB"),
                ("normalmap_texture", "Normal", "normal", "raw"),
            )
            used_textures = []
            for source_name, child, target_name, colorspace in textures:
                value = shader_values.get("inputs:" + source_name)
                if not isinstance(value, Sdf.AssetPath) or not value.path:
                    continue
                tex = new_prim(layer, base.AppendChild("Portable" + child), "Shader")
                attribute(tex, "info:id", Sdf.ValueTypeNames.Token,
                          "UsdUVTexture", uniform=True)
                attribute(tex, "inputs:file", Sdf.ValueTypeNames.Asset, value)
                attribute(tex, "inputs:sourceColorSpace", Sdf.ValueTypeNames.Token, colorspace)
                attribute(tex, "inputs:st", Sdf.ValueTypeNames.Float2,
                          connect=reader.path.AppendProperty("outputs:result"))
                attribute(tex, "inputs:wrapS", Sdf.ValueTypeNames.Token, "repeat")
                attribute(tex, "inputs:wrapT", Sdf.ValueTypeNames.Token, "repeat")
                if target_name == "normal":
                    attribute(tex, "inputs:scale", Sdf.ValueTypeNames.Float4,
                              Gf.Vec4f(2, 2, 2, 1))
                    attribute(tex, "inputs:bias", Sdf.ValueTypeNames.Float4,
                              Gf.Vec4f(-1, -1, -1, 0))
                attribute(tex, "outputs:rgb", Sdf.ValueTypeNames.Float3)
                target = surface_prim.attributes.get("inputs:" + target_name)
                if target is None:
                    target = attribute(surface_prim, "inputs:" + target_name,
                                       Sdf.ValueTypeNames.Normal3f)
                target.connectionPathList.explicitItems = [tex.path.AppendProperty("outputs:rgb")]
                used_textures.append(value.path)
            mode = "mdl_only_to_preview_surface"
        else:
            used_textures = []
            mode = "existing_preview_surface_retained"
        for prop in list(material.properties):
            if prop.name.startswith("outputs:mdl:"):
                material.RemoveProperty(prop)
        removed_path = str(shader.path)
        del material.nameChildren[shader.name]
        changes.append({"material": str(material.path), "mode": mode,
                        "removed_mdl_shader": removed_path,
                        "textures_preserved": used_textures})
    # Referencing layers can override MDL texture inputs without repeating the
    # shader definition. Translate these stronger opinions as well, so that the
    # exported material uses the composed scene's actual texture selections.
    overrides = [
        p for p in prim_specs(layer)
        if p.name == "Shader" and "info:mdl:sourceAsset" not in p.attributes
        and any(name in p.attributes for name in
                ("inputs:diffuse_texture", "inputs:normalmap_texture"))
    ]
    for shader in overrides:
        allowed = {"inputs:diffuse_texture", "inputs:normalmap_texture"}
        assert set(shader.properties.keys()).issubset(allowed), shader.path
        material = layer.GetPrimAtPath(shader.path.GetParentPath())
        used_textures = []
        for source_name, child in (("diffuse_texture", "BaseColor"),
                                   ("normalmap_texture", "Normal")):
            spec = shader.attributes.get("inputs:" + source_name)
            if spec is None:
                continue
            tex = Sdf.CreatePrimInLayer(layer, material.path.AppendChild("Portable" + child))
            attribute(tex, "inputs:file", Sdf.ValueTypeNames.Asset, spec.default)
            used_textures.append(spec.default.path)
        removed_path = str(shader.path)
        del material.nameChildren[shader.name]
        changes.append({"material": str(material.path),
                        "mode": "mdl_texture_overrides_preserved",
                        "removed_mdl_shader": removed_path,
                        "textures_preserved": used_textures})
    return changes


def snapshot(stage):
    """Capture every non-material prim and property, including mesh arrays.

    Asset values are handled separately by the dependency audit. All geometry,
    transforms, joints, collision properties, sensor settings, and lighting are
    compared by their composed values before and after packaging.
    """
    prims, values, materials, shader_counts, textures = {}, {}, [], Counter(), []
    counts = Counter()
    for prim in stage.TraverseAll():
        if prim.IsA(UsdShade.Material):
            materials.append(str(prim.GetPath()))
        if prim.IsA(UsdShade.Shader):
            shader_counts[str(prim.GetAttribute("info:id").Get())] += 1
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
        # Material/shader nodes are the documented portability change.
        if prim.IsA(UsdShade.Material) or prim.IsA(UsdShade.Shader):
            continue
        path = str(prim.GetPath())
        prims[path] = {
            "type": prim.GetTypeName(), "active": prim.IsActive(),
            "instanceable": prim.IsInstanceable(),
            "apis": list(prim.GetAppliedSchemas()),
            "variants": prim.GetVariantSets().GetAllVariantSelections(),
        }
        for attr in prim.GetAttributes():
            if attr.GetTypeName() in (Sdf.ValueTypeNames.Asset, Sdf.ValueTypeNames.AssetArray):
                continue
            # Hash the canonical Python representation to keep the receipt small.
            vals = [("default", repr(attr.Get()))]
            vals.extend((str(t), repr(attr.Get(t))) for t in attr.GetTimeSamples())
            values[str(attr.GetPath())] = hashlib.sha256(repr(vals).encode()).hexdigest()
        for rel in prim.GetRelationships():
            values[str(rel.GetPath())] = [str(p) for p in rel.GetTargets()]
    counts["prims"] = len(list(stage.TraverseAll()))
    counts["materials"] = len(materials)
    metadata = {key: stage.GetMetadata(key) for key in
                ("upAxis", "metersPerUnit", "startTimeCode", "endTimeCode",
                 "timeCodesPerSecond", "framesPerSecond", "kilogramsPerUnit")}
    return {"prims": prims, "properties": values, "counts": dict(counts),
            "materials": sorted(materials), "shader_counts": dict(shader_counts),
            "scene_metadata": metadata}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=Path("/workspace/navigation"))
    parser.add_argument("--report", type=Path,
                        default=Path("reports/usdz_export_20261114"))
    parser.add_argument("--output", type=Path,
                        default=Path("exports/isaac_sim/scanned_kitchen_v1_with_robot.usdz"))
    parser.add_argument("--verify-existing", action="store_true",
                        help="Resume verification of an already staged package")
    parser.add_argument("--rebuild", action="store_true",
                        help="Rebuild this task's generated export after a correction")
    args = parser.parse_args()
    root = args.project.resolve()
    report = root / args.report
    output = root / args.output
    report.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    assert args.verify_existing or args.rebuild or not output.exists(), f"Refusing to replace {output}"
    staging = report / "staging"
    assert args.verify_existing or args.rebuild or not staging.exists(), "Use a fresh report directory for a new export"
    staging.mkdir(exist_ok=args.verify_existing or args.rebuild)

    pending = [root / ENTRY]
    files, sources, edges, mdl_runtime = set(), {}, [], []
    while pending:
        path = pending.pop()
        if path in files:
            continue
        assert path.is_relative_to(root), f"Asset outside project: {path}"
        if path.suffix.lower() == ".mdl":
            mdl_runtime.append({"path": str(path.relative_to(root)),
                                "exists": path.is_file(),
                                "replacement": "portable UsdPreviewSurface in export only"})
            continue
        assert path.is_file(), f"Missing required asset: {path}"
        files.add(path)
        rel = str(path.relative_to(root))
        sources[rel] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
        if path.suffix.lower() not in USD_SUFFIXES:
            continue
        layer = Sdf.Layer.FindOrOpen(str(path))
        assert layer, path
        for authored in asset_paths(layer):
            dependency = resolve_source(root, layer, authored)
            edges.append({"layer": rel, "authored": authored,
                          "dependency": str(dependency.relative_to(root))})
            pending.append(dependency)
    print(f"Discovered {len(files)} source files; "
          f"{sum(v['bytes'] for v in sources.values())} bytes", flush=True)
    write_json(report / "source_inventory.json", sources)

    mapped = {}
    for path in files:
        rel = path.relative_to(root)
        mapped[path] = staging / (rel.with_suffix(".usdc")
                                   if path.suffix.lower() in USD_SUFFIXES else rel)
    assert len(set(mapped.values())) == len(mapped), "Export filename collision"
    material_changes, copied_layers = [], []
    # Copy the source files into a separate tree before changing any asset path.
    for path in sorted(files):
        target = mapped[path]
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() in USD_SUFFIXES:
            original = Sdf.Layer.FindOrOpen(str(path))
            clone = Sdf.Layer.CreateAnonymous()
            clone.TransferContent(original)
            changes = portable_materials(clone)
            for change in changes:
                change["source_layer"] = str(path.relative_to(root))
            material_changes.extend(changes)

            def localize(authored):
                if not authored:
                    return authored
                dep = resolve_source(root, original, authored)
                assert dep in mapped, f"Unconverted material dependency: {authored}"
                relative = os.path.relpath(mapped[dep], target.parent)
                return relative if relative.startswith(".") else "./" + relative

            UsdUtils.ModifyAssetPaths(clone, localize)
            if not args.verify_existing:
                assert clone.Export(str(target)), target
            assert target.is_file(), target
            copied_layers.append(target)
        else:
            if not args.verify_existing:
                shutil.copyfile(path, target)

    local_entry = mapped[root / ENTRY]
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(local_entry)))
    assert not unresolved, f"Unresolved staged assets: {unresolved}"
    stage = Usd.Stage.Open(str(local_entry), load=Usd.Stage.LoadAll)
    assert stage and not stage.GetCompositionErrors(), stage.GetCompositionErrors()
    baseline = snapshot(stage)
    assert baseline["counts"].get("joints", 0) > 0
    assert baseline["counts"].get("meshes", 0) > 0
    assert baseline["counts"].get("lights", 0) >= 17
    write_json(report / "staged_scene.json", baseline)
    print("Staged scene:", baseline["counts"], flush=True)

    # Put a concise default layer first, followed by every discovered asset,
    # including inactive variants and textures referenced only by those variants.
    wrapper = staging / "classroom_with_robot.usdc"
    if not args.verify_existing:
        wrapper_layer = Sdf.Layer.FindOrOpen(str(wrapper)) if wrapper.exists() else Sdf.Layer.CreateNew(str(wrapper))
        wrapper_layer.subLayerPaths = [str(local_entry.relative_to(staging))]
        wrapper_layer.defaultPrim = "World"
        # Stage metadata is read from the root layer; a sublayer wrapper alone
        # would silently reset the scene's Z axis, meter scale, and timeline.
        for key, value in baseline["scene_metadata"].items():
            if value is not None:
                wrapper_layer.pseudoRoot.SetInfo(key, value)
        wrapper_layer.Save()
        building = output.with_suffix(".building.usdz")
        with Sdf.ZipFileWriter.CreateNew(str(building)) as writer:
            assert writer.AddFile(str(wrapper), wrapper.name)
            for target in sorted(mapped.values()):
                assert writer.AddFile(str(target), str(target.relative_to(staging)))
        os.replace(building, output)
    assert output.is_file() and output.stat().st_size > 0
    print("Wrote package:", output, output.stat().st_size, flush=True)

    zip_checks = []
    with zipfile.ZipFile(output) as archive, open(output, "rb") as raw:
        assert archive.testzip() is None
        assert archive.namelist()[0] == wrapper.name
        assert len(archive.namelist()) == len(files) + 1
        for item in archive.infolist():
            raw.seek(item.header_offset)
            header = raw.read(30)
            name_len, extra_len = struct.unpack_from("<HH", header, 26)
            data_offset = item.header_offset + 30 + name_len + extra_len
            assert data_offset % 64 == 0, item.filename
            assert item.compress_type == zipfile.ZIP_STORED, item.filename
            assert not item.flag_bits & 1, item.filename
            assert not item.filename.startswith("/") and ".." not in Path(item.filename).parts
            assert hashlib.sha256(archive.read(item)).hexdigest() == sha256(staging / item.filename)
            zip_checks.append({"path": item.filename, "bytes": item.file_size,
                               "sha256": sha256(staging / item.filename),
                               "offset_64_aligned": True})
    write_json(report / "package_contents.json", zip_checks)

    # A new reader process must repeat these checks with the USDZ mounted alone.
    check = Usd.Stage.Open(str(output), load=Usd.Stage.LoadAll)
    assert check and not check.GetCompositionErrors(), check.GetCompositionErrors()
    packaged = snapshot(check)
    assert packaged == baseline, "Composed scene differs from staged scene"
    packaged_layers, packaged_assets, missing = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(output)))
    assert not missing, f"Package dependencies missing: {missing}"
    assert all(l.identifier == str(output) or Ar.IsPackageRelativePath(l.identifier)
               for l in check.GetUsedLayers() if not l.anonymous), "Layer resolves outside package"
    unresolved_attributes, external_attributes = [], []
    for prim in check.TraverseAll():
        for attr in prim.GetAttributes():
            if attr.GetTypeName() != Sdf.ValueTypeNames.Asset:
                continue
            value = attr.Get()
            if value and value.path:
                if not value.resolvedPath:
                    unresolved_attributes.append(str(attr.GetPath()))
                elif not Ar.IsPackageRelativePath(value.resolvedPath):
                    external_attributes.append((str(attr.GetPath()), value.resolvedPath))
    assert not unresolved_attributes, unresolved_attributes
    assert not external_attributes, external_attributes
    assert all(sha256(root / rel) == data["sha256"] for rel, data in sources.items())

    receipt = {
        "status": "packaged_and_offline_composition_verified",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_entry": str(ENTRY), "output": str(args.output),
        "output_bytes": output.stat().st_size, "output_sha256": sha256(output),
        "source_files": len(sources),
        "source_bytes": sum(v["bytes"] for v in sources.values()),
        "source_extensions": dict(Counter(Path(p).suffix.lower() for p in sources)),
        "source_fingerprints_unchanged": True,
        "source_inventory": sources, "source_dependencies": edges,
        "renderer_shader_modules_replaced_in_export": mdl_runtime,
        "material_changes": material_changes,
        "package_files": len(zip_checks), "scene_counts": baseline["counts"],
        "all_source_textures_included_without_changes": True,
        "all_variants_included": True,
        "package_composition_errors": [], "unresolved_dependencies": list(missing),
        "external_asset_paths": external_attributes,
        "unresolved_asset_attributes": unresolved_attributes,
        "composed_scene_matches_staging": True,
        "zip_crc_sha256_alignment_and_storage_checks_passed": True,
        "usd_version": Usd.GetVersion(),
        "isolated_mount_validation_pending": True,
        "simulation_started": False, "model_calls": 0, "motion_started": False,
        "scope": "Current registered Isaac Sim scene and robot, including all referenced textures; "
                 "renderer-specific MDL networks use portable USD Preview Surface in the export. "
                 "No simulation or cross-renderer visual equivalence certification.",
    }
    write_json(report / "receipt.json", receipt)
    print(json.dumps({k: receipt[k] for k in ["status", "output_bytes", "output_sha256",
                                           "package_files", "scene_counts"]}), flush=True)


if __name__ == "__main__":
    main()
