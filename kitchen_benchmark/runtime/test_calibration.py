import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from calibration import read_calibrations


class CalibrationTests(unittest.TestCase):
    def test_loads_only_matching_verified_geometry(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"pads.json"
            path.write_text(json.dumps(dict(schema="kitchen-fixture-calibration-v1",
                  robot_layer_sha256="robot-a",values={"pad_patches_verified":True})))
            values,receipts = read_calibrations([path],{"asset_sha256":{}},"robot-a")
            self.assertTrue(values["pad_patches_verified"])
            self.assertEqual(receipts[0]["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            with self.assertRaisesRegex(ValueError,"another robot"):
                read_calibrations([path],{"asset_sha256":{}},"robot-b")

    def test_fixture_requires_matching_workstation_layer(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"fixture.json"
            m={"asset_sha256":{"scene/workstations.usda":"kitchen"}}
            f=dict(schema="kitchen-fixture-calibration-v1",robot_layer_sha256="robot",
                   values={"basin_bottom_verified":True})
            path.write_text(json.dumps(f))
            with self.assertRaisesRegex(ValueError,"workstation layer"):
                read_calibrations([path],m,"robot")
            f["asset_sha256"]={"scene/workstations.usda":"other"}
            path.write_text(json.dumps(f))
            with self.assertRaisesRegex(ValueError,"layer mismatch"):
                read_calibrations([path],m,"robot")
