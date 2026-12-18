"""Load private scorer calibrations bound to the exact robot or scene layers."""
import hashlib
import json


def read_calibrations(paths, manifest, robot_sha):
    values = {}
    receipts = []
    for path in paths:
        raw = path.read_bytes()
        fragment = json.loads(raw)
        if fragment.get("schema") != "kitchen-fixture-calibration-v1":
            raise ValueError(f"Unexpected calibration schema in {path}")
        expected = fragment.get("asset_sha256", {})
        robot = fragment.get("robot_layer_sha256")
        if not expected and not robot:
            raise ValueError(f"Unbound calibration: {path}")
        if robot is not None and robot != robot_sha:
            raise ValueError(f"Calibration belongs to another robot: {path}")
        for layer, sha in expected.items():
            if manifest["asset_sha256"].get(layer) != sha:
                raise ValueError(f"Calibration layer mismatch: {layer}")
        for key, value in fragment["values"].items():
            if key in values and value != values[key]:
                raise ValueError(f"Conflicting calibration for {key}")
            if key.startswith("pad_patch") and not robot:
                raise ValueError("Finger calibration must name the exact robot layer")
            if key in ("basin_bottom_verified","handle_shape_verified","fridge_cavity","sink_basin",
                       "door_clear_angle_rad","front_y") and "scene/workstations.usda" not in expected:
                raise ValueError("Fixture calibration must name the workstation layer")
            values[key] = value
        receipts.append(dict(file=path.name,sha256=hashlib.sha256(raw).hexdigest()))
    return values, receipts
