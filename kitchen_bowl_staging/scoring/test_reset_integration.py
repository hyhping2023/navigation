"""Integration with the actual manifest generator, using manufactured telemetry."""

import copy
import math
import unittest

from .live import geometry, make_frame, Rigid
from .manifest_adapter import CAPABILITIES, score_manifest
from .scorer import TASKS
from .test_live import sample, state

try:
    from ..tasks.manifest import instance
except ImportError:
    from tasks.manifest import instance


def synthetic_reset(task, index):
    m = instance(task, "dev", index)
    states, hands, _ = sample()
    contacts = []
    for k, p in m["objects"].items():
        s = state(p["position_m"])
        s["quat_xyzw"] = p["orientation_xyzw"]
        states[k] = s
        vertices = Rigid(s).world(geometry(k)[0])
        deepest = vertices[vertices[:, 2].argmin()]
        shape = "Handle" if k == "Knife_B" else "Body"
        contacts.append(
            dict(
                a="/Props/" + k + "/" + shape,
                b="/Workstations/" + p["support"] + "/top",
                point=deepest.tolist(),
                normal=[0.0, 0.0, 1.0],
                impulse=0.1,
            )
        )
    aliases = {"/Workstations/FridgeShelf/top": "FridgeShelf"}
    door = {"angle": math.radians(m["door_angle_deg"]), "speed": 0.0}
    f = make_frame(0, states, contacts, door, m, hand_geometry=hands, violations=[], collider_ids=aliases)
    caps = {k: True for k in CAPABILITIES + ("passive_door", "blade_reference", "pad_patches")}
    tr = dict(
        schema="kitchen-evaluator-v1",
        physical_id=m["physical_id"],
        instance_id=m["instance_id"],
        capabilities=caps,
        physics_hz=60,
        frames=[f],
    )
    return m, tr


class RealResetIntegration(unittest.TestCase):
    def test_all_reset_records_configure_and_motionless_tick_fails(self):
        calibration = dict(
            handle_shape_verified=True,
            basin_bottom_verified=True,
            door_clear_angle_rad=0.8,
            front_y=1.01,
            fridge_cavity=[[1.38, 0.50, 1.1], [1.86, 1.01, 1.35]],
            sink_basin=[[0.7, 3.4, 0.7], [1.0, 3.8, 0.9]],
        )
        for task in TASKS:
            for index in (0, 1):
                with self.subTest(task=task, index=index):
                    m, tr = synthetic_reset(task, index)
                    r = score_manifest(m, tr, calibration)
                    self.assertTrue(r["valid"], r)
                    self.assertFalse(r["success"], r)


class FixtureShapeEvidence(unittest.TestCase):
    def test_outer_volume_cannot_substitute_for_bottom_contact_observability(self):
        m, tr = synthetic_reset("S1", 0)
        cal = dict(sink_basin=[[0.7, 3.4, 0.7], [1.0, 3.8, 0.9]], basin_bottom_verified=False)
        self.assertFalse(score_manifest(m, tr, cal)["valid"])

    def test_passive_hinge_without_measured_handle_shape_is_unscorable(self):
        m, tr = synthetic_reset("U3", 0)
        self.assertEqual(m["roles"]["direction"], "open")
        self.assertFalse(
            score_manifest(m, tr, dict(door_clear_angle_rad=0.8, handle_shape_verified=False))["valid"]
        )


class CloseOnlyCalibration(unittest.TestCase):
    def test_closing_requires_doorway_geometry_but_no_opening_threshold(self):
        m, tr = synthetic_reset("U3", 1)
        self.assertEqual(m["roles"]["direction"], "close")
        r = score_manifest(m, tr, dict(front_y=1.01, fridge_cavity=[[1.38, 0.50, 1.1], [1.86, 1.01, 1.35]]))
        self.assertTrue(r["valid"], r)
        self.assertFalse(r["success"])
