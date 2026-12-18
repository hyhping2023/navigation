import copy
import unittest
from .test_scorer import p_case, frame, body
from . import manifest_adapter as adapter


def raw_pick():
    cfg, frames = p_case("P1")
    frames = [copy.deepcopy(f) for f in frames]
    layout = {"WaterBottle_A": {}}
    record = dict(
        task_id="P1",
        instance_id="dev-p1",
        physical_id="abc",
        objects=layout,
        roles={"hand": "right"},
        regions={
            "blue_target": dict(
                center_m=[0.5, 0, 0], size_m=[0.16, 0.16], yaw_deg=0, shape="rectangle", support="TableA"
            )
        },
    )
    for fs in frames:
        fs["objects"]["WaterBottle_A"] = fs["objects"].pop("bottle")
        for field in ("supports", "base_supports"):
            if fs["objects"]["WaterBottle_A"][field]:
                fs["objects"]["WaterBottle_A"][field] = ["TableA"]
        for p in fs["contacts"]:
            p["b"] = "WaterBottle_A"
    trace = dict(
        schema="kitchen-evaluator-v1",
        physics_hz=60,
        instance_id="dev-p1",
        physical_id="abc",
        capabilities={
            key: True
            for key in (
                "contact_shapes",
                "support_contacts",
                "rigid_geometry",
                "rigid_twist",
                "hand_relative_speed",
                "safety_monitor",
                "pad_patches",
            )
        },
        frames=frames,
    )
    return record, trace


class ManifestAdapterTests(unittest.TestCase):
    def test_actual_layout_names_and_rotated_marker(self):
        m, tr = raw_pick()
        untouched = copy.deepcopy(tr)
        self.assertTrue(adapter.score_manifest(m, tr)["success"])
        self.assertEqual(tr, untouched)
        m["regions"]["blue_target"].update(center_m=[0.55, 0, 0], size_m=[0.21, 0.06], yaw_deg=0)
        self.assertTrue(adapter.score_manifest(m, tr)["success"])
        m["regions"]["blue_target"]["yaw_deg"] = 90
        self.assertFalse(adapter.score_manifest(m, tr)["success"])

    def test_missing_capabilities_and_mismatched_identity(self):
        for key in ("instance_id", "physical_id", "physics_hz", "schema", "capabilities"):
            m, tr = raw_pick()
            del tr[key]
            self.assertFalse(adapter.score_manifest(m, tr)["valid"])
        m, tr = raw_pick()
        tr["capabilities"]["support_contacts"] = False
        self.assertFalse(adapter.score_manifest(m, tr)["valid"])

    def test_nominal_fridge_dimensions_cannot_substitute_for_calibration(self):
        m, tr = raw_pick()
        m.update(task_id="U3", roles={"direction": "open"}, fixtures={"MiniFridge": {"yaw_deg": 0}})
        self.assertFalse(adapter.score_manifest(m, tr)["valid"])


class CalibrationGates(unittest.TestCase):
    def test_grasp_requires_calibrated_pad_surfaces(self):
        m, tr = raw_pick()
        tr["capabilities"]["pad_patches"] = False
        self.assertFalse(adapter.score_manifest(m, tr)["valid"])
