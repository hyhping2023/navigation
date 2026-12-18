"""Check saved ideal camera depth definitions and RGB/native-depth FOV separation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    folder = args.runtime_dir.resolve()
    output = args.output_dir.resolve()
    if output.exists():
        raise RuntimeError("Use a new output directory for a geometry check")
    output.mkdir(parents=True)
    runtime = json.loads((folder / "runtime.json").read_text())
    if runtime["status"] != "passed":
        raise RuntimeError("Requires a complete stationary RGB-D validation")
    capture = np.load(folder / "rgbd.npz")
    z = capture["native_depth_optical_z_m"]
    observed_range = capture["native_depth_range_m"]
    k = capture["depth_intrinsics"]
    krgb = capture["rgb_intrinsics"]
    yy, xx = np.indices(z.shape)
    # Raster sample centers; half-pixel convention is recorded explicitly.
    rx, ry = (xx + 0.5 - k[0, 2]) / k[0, 0], (yy + 0.5 - k[1, 2]) / k[1, 1]
    expected_range = z * np.sqrt(1 + rx * rx + ry * ry)
    valid = np.isfinite(z) & np.isfinite(observed_range) & (z > 0)
    error = np.abs(expected_range[valid] - observed_range[valid])
    stage = Usd.Stage.Open(runtime["scene"])
    cache = UsdGeom.XformCache()
    base = stage.GetPrimAtPath("/World/L1Air/DemoPhysics/Base")
    paths = {"rgb": "/World/L1Air/DemoPhysics/Base/FemtoBoltMount/RGB",
             "depth": "/World/L1Air/DemoPhysics/Base/FemtoBoltMount/Depth"}
    base_inverse = cache.GetLocalToWorldTransform(base).GetInverse()
    camera_to_base = {name: np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)) * base_inverse)
                      for name, path in paths.items()}
    native_mask = capture["native_valid_mask"]
    xyz_gl = np.stack((rx[native_mask] * z[native_mask], -ry[native_mask] * z[native_mask],
                       -z[native_mask], np.ones(native_mask.sum())), axis=1)
    # USD matrices act on row vectors; depth is converted OpenCV optical -> OpenGL.
    points_rgb_gl = xyz_gl @ camera_to_base["depth"] @ np.linalg.inv(camera_to_base["rgb"])
    zr = -points_rgb_gl[:, 2]
    u = krgb[0, 0] * points_rgb_gl[:, 0] / zr + krgb[0, 2]
    v = krgb[1, 1] * (-points_rgb_gl[:, 1]) / zr + krgb[1, 2]
    height, width = capture["rgb"].shape[:2]
    inside = (zr > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    # Z-buffer only the original valid native-depth measurements; holes stay holes.
    pixel = np.floor(v[inside]).astype(int) * width + np.floor(u[inside]).astype(int)
    buffer = np.full(height * width, np.inf, dtype=np.float32)
    np.minimum.at(buffer, pixel, zr[inside].astype(np.float32))
    aligned_valid = np.isfinite(buffer).reshape(height, width)
    aligned = np.where(np.isfinite(buffer), buffer, 0).reshape(height, width)
    np.savez_compressed(output / "aligned_depth_from_native.npz", depth_optical_z_m=aligned,
                        valid_mask=aligned_valid, source_native_valid_mask=native_mask,
                        source_inside_rgb_fov_mask=inside,
                        source_depth_to_base=camera_to_base["depth"],
                        source_rgb_to_base=camera_to_base["rgb"])
    report = {"scope": "ideal_sensor_geometry_component_check_not_navigation",
              "runtime_source": str(folder), "raster_sample_offset": 0.5,
              "source_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "range_vs_optical_depth_error_m": {"median": float(np.median(error)),
                                                  "p95": float(np.quantile(error, 0.95)),
                                                  "maximum": float(error.max())},
              "native_valid_points": int(native_mask.sum()),
              "points_inside_rgb_fov": int(inside.sum()),
              "points_outside_rgb_fov": int((~inside).sum()),
              "outside_rgb_fraction": float((~inside).mean()),
              "aligned_depth": {"method": "native_depth_projection_with_nearest_z_buffer",
                                "valid_pixels": int(aligned_valid.sum()),
                                "valid_fraction": float(aligned_valid.mean()),
                                "invalid_value": 0, "ideal_rgb_depth_used": False,
                                "hole_filling": False},
              "camera_opengl_to_base_row_matrices": {key: value.tolist() for key, value in camera_to_base.items()},
              "checks": {"range_definition_consistent": bool(np.quantile(error, 0.95) < 0.01),
                         "native_depth_preserves_extra_fov": bool((~inside).sum() > 0),
                         "rgb_depth_overlap_exists": bool(inside.sum() > 0)},
              "limits": ["Ideal pinhole geometry only, not a Femto ToF calibration acceptance.",
                         "FOV overlap is geometric; visibility/occlusion must be handled when creating aligned depth.",
                         "No RGB-aligned depth is filled from ideal debug-only RGB depth."]}
    report["all_checks_passed"] = all(report["checks"].values())
    (output / "rgbd_geometry.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"checks": report["checks"], "p95_error_m": report["range_vs_optical_depth_error_m"]["p95"],
                      "native_outside_rgb_fraction": report["outside_rgb_fraction"]}))
    return 0 if report["all_checks_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
