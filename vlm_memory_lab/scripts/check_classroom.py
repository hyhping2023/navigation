"""Copy and remap USD layers into a new validation run; never edit source assets."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils


ROOT = Path(__file__).resolve().parents[2]
LEGACY_ROOT = "/data2/share/huangyehua/navigation/"
SCENE = ROOT / "classroom_scene/maps/scanned_kitchen_v1/navigation.usda"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(stage: Usd.Stage) -> dict:
    prims = list(stage.Traverse())
    cameras = []
    joints = []
    for prim in prims:
        if prim.IsA(UsdGeom.Camera):
            c = UsdGeom.Camera(prim)
            cameras.append({"path": str(prim.GetPath()), "focal_length": c.GetFocalLengthAttr().Get(),
                            "horizontal_aperture": c.GetHorizontalApertureAttr().Get(),
                            "vertical_aperture": c.GetVerticalApertureAttr().Get(),
                            "clipping_range": list(c.GetClippingRangeAttr().Get())})
        if prim.IsA(UsdPhysics.Joint):
            joints.append({"path": str(prim.GetPath()), "type": prim.GetTypeName(),
                           "body0": [str(x) for x in prim.GetRelationship("physics:body0").GetTargets()],
                           "body1": [str(x) for x in prim.GetRelationship("physics:body1").GetTargets()],
                           "target_velocity": prim.GetAttribute("drive:angular:physics:targetVelocity").Get()})
    return {"prim_count": len(prims), "used_layers": len(stage.GetUsedLayers()),
            "composition_errors": [str(x) for x in stage.GetCompositionErrors()],
            "meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage),
            "up_axis": UsdGeom.GetStageUpAxis(stage), "time_codes_per_second": stage.GetTimeCodesPerSecond(),
            "physics_scenes": [str(p.GetPath()) for p in prims if p.IsA(UsdPhysics.Scene)],
            "articulation_roots": [str(p.GetPath()) for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI)],
            "collision_prims": sum(p.HasAPI(UsdPhysics.CollisionAPI) and
                                    p.GetAttribute("physics:collisionEnabled").Get() is not False for p in prims),
            "cameras": cameras, "joints": joints}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.run_dir.resolve()
    adapted_root = out / "assets/layers"
    if (out / "asset_manifest.json").exists():
        raise RuntimeError("Refusing to overwrite an existing asset adaptation")
    out.mkdir(parents=True, exist_ok=True)
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "source_scene": str(SCENE),
              "scope": "offline_USD_input_adaptation", "original": inventory(Usd.Stage.Open(str(SCENE))),
              "layers": [], "remaps": [], "unresolved": [], "runtime_modules": [],
              "disabled_embedded_physics_scenes": []}
    visited: dict[Path, Path] = {}

    def adapt(source: Path) -> Path:
        source = source.resolve()
        if source in visited:
            return visited[source]
        relative = source.relative_to(ROOT)
        target = adapted_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        visited[source] = target
        original = Sdf.Layer.FindOrOpen(str(source))
        if not original:
            raise RuntimeError(f"Cannot open USD layer: {source}")
        copied = Sdf.Layer.CreateAnonymous(source.name)
        copied.TransferContent(original)

        def remap(asset: str) -> str:
            if not asset:
                return asset
            if asset == "OmniPBR.mdl":
                import importlib.util
                spec = importlib.util.find_spec("isaacsim")
                installed = Path(next(iter(spec.submodule_search_locations)))
                module = installed / "kit/mdl/core/Base/OmniPBR.mdl"
                if module.is_file():
                    report["runtime_modules"].append({"asset": asset, "resolved": str(module),
                                                       "sha256": sha(module)})
                    return str(module)
            if asset.startswith(LEGACY_ROOT):
                resolved = ROOT / asset[len(LEGACY_ROOT):]
            elif "://" in asset:
                report["unresolved"].append({"source_layer": str(source), "asset": asset, "reason": "external_uri"})
                return asset
            else:
                candidate = Path(asset)
                resolved = candidate if candidate.is_absolute() else source.parent / candidate
            resolved = resolved.resolve()
            if not resolved.exists():
                report["unresolved"].append({"source_layer": str(source), "asset": asset,
                                             "resolved": str(resolved), "reason": "missing"})
                return str(resolved)
            result = adapt(resolved) if resolved.suffix.lower() in {".usd", ".usda", ".usdc"} else resolved
            if str(result) != asset:
                report["remaps"].append({"source_layer": str(source), "authored_asset": asset,
                                         "local_source": str(resolved), "adapted_asset": str(result)})
            return str(result)

        UsdUtils.ModifyAssetPaths(copied, remap)
        if not copied.Export(str(target)):
            raise RuntimeError(f"Cannot export adapted layer: {target}")
        report["layers"].append({"source": str(source), "source_sha256": sha(source),
                                  "adapted": str(target), "adapted_sha256": sha(target),
                                  "adapted_bytes": target.stat().st_size})
        return target

    scene = adapt(SCENE)
    # Imported furniture may contain its own physics scene; the room owns physics.
    wrapper_path = out / "assets/classroom_lab.usda"
    wrapper = Usd.Stage.CreateNew(str(wrapper_path))
    wrapper.GetRootLayer().subLayerPaths = [str(scene)]
    for path in inventory(wrapper)["physics_scenes"]:
        if path != "/World/PhysicsScene":
            wrapper.OverridePrim(path).SetActive(False)
            report["disabled_embedded_physics_scenes"].append(path)
    wrapper.GetRootLayer().Save()
    report["adapted_scene"] = str(wrapper_path)
    report["adapted"] = inventory(wrapper)
    report["source_layers_unchanged"] = all(sha(Path(x["source"])) == x["source_sha256"] for x in report["layers"])
    report["checks"] = {"composition": not report["adapted"]["composition_errors"],
                        "all_assets_local_and_present": not report["unresolved"],
                        "single_physics_scene": len(report["adapted"]["physics_scenes"]) == 1,
                        "robot_articulation": len(report["adapted"]["articulation_roots"]) == 1,
                        "full_scene_prim_count": report["adapted"]["prim_count"] >= 859,
                        "wheel_drives_initially_zero": all(j["target_velocity"] == 0 for j in report["adapted"]["joints"]),
                        "source_layers_unchanged": report["source_layers_unchanged"]}
    report["all_checks_passed"] = all(report["checks"].values())
    report["navigation_runs"] = 0
    (out / "asset_manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"run_dir": str(out), "checks": report["checks"], "original_prims": report["original"]["prim_count"],
                      "adapted_prims": report["adapted"]["prim_count"], "layers": len(report["layers"]),
                      "unresolved": report["unresolved"]}, ensure_ascii=False))
    return 0 if report["all_checks_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
