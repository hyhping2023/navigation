# Dry sink and refrigerator fixture calibration

The runtime can load `calibration/fixtures.json` with `--calibration calibration/fixtures.json`. It checks the SHA-256 of the workstation composition before use. The source sink and refrigerator asset hashes are also recorded for review. Keep this fragment with the matching asset versions. The scorer receives only the fragment's `values` dictionary. The contact adapter maps the exposed door bar's actual collision path to `FridgeDoor.handle`. Other door shapes retain their panel classification.

The usable fridge opening begins at kitchen y=0.91445 m. The interior cavity spans x=[1.400,1.840], y=[0.51845,0.91445], z=[0.871,1.341] m. The shelf surface is at z=1.12750 m. The source hinge pivot is (1.4020,0.91195,1.1110) m. A directional 7 mm probe hit the exposed bar at approximately (1.8134,1.0014,1.1200) m. A separate top-panel control loaded a different collider. This qualification identifies the grip shape and doorway. A successful robot grasp, a collision-free bimanual withdrawal and an accepted clearance angle require robot evidence.

At the sink, a cup over the drain insert settled upright at z≈0.579 m with measured load on `Sink054_Funnel001`. A simultaneous cup at (.92,3.34) over a visually solid portion of the basin fell to the classroom floor. A third cup initialized at the rim-side site (.642,3.25) also escaped the sink. The mesh survey records the fixture's appearance, including an outer rim near z=0.761 m. Only the drain site produced a stable sink contact in these probes. Both S1 and S2 remain disabled. The historical `runs/fixture_sink_hulls_v4/physics.json` reproduces the central cup height and final speed. Its state trajectory lacks collider-specific contact measurements.

A zero-gravity object fixed at a nominal 2 mm gap generated PhysX proximity reports for the entire control with zero impulse. Its gravity-loaded twin rested on the pedestal with positive normal load and negligible separation. A complex contact manifold can assign impulse to different points from its smallest separation. The central cup showed this on the drain insert. The evidence summary records pair-level near/load checks and same-point checks separately, including events retained while sleeping. The diagnostic 0.5 mm comparison does not set a benchmark scoring threshold.

## Reproduction

From the benchmark directory on fyp, with the original kitchen and its dependencies available:

```sh
source /home/ubuntu/isaaclab3-sim62.env
python calibration/inspect_mesh.py --output calibration/mesh_survey.json
# Use an allocated free GPU index and a new run directory for the Isaac app.
bash runtime/launch_one.sh 3 calibration_fixtures_repeat calibration/probe.py --output runs/calibration_fixtures_repeat
python calibration/summarize.py --survey calibration/mesh_survey.json --control runs/calibration_fixtures_repeat/contacts.jsonl.gz --out-dir runs/calibration_fixtures_repeat/derived
```

The checked fragment comes from `runs/calibration_fixtures_v3/contacts.jsonl.gz`. Its digest and the measured per-body, per-shape results are in `fixture_evidence.json`. Earlier attempts remain under `runs/calibration_fixtures_v1` and `runs/calibration_fixtures_v2`. The first recorded body states without contact processing. The second recorded gravity-controlled sink and panel contacts plus transient unloaded handle proximity. The third used a single initialization velocity on a free, gravity-disabled probe to generate a real lateral handle impact.

The public hold caller ran the calibrated U3-close development instance for 90 physics steps. The hinge remained at 56.4525°, all 91 measured frames had empty violation lists, and both live and offline scoring returned a valid negative with the first missing stage `pushed_closed`. See `u3_close_control.json` and `runs/u3_close_cal_hold_v1`.

The source door hinge rotates about +Z from cabinet body to moving door. In the calibrated starting RGB, the exposed grip bar and panel contact sites lie outside the camera view. `visibility.py` samples 720 panel points over 12 door angles using that real camera-to-dock transform. Among 650 frontal-grid docks, 132 clear the nominal CAD chassis exclusions and one has any in-range visible point at the start. None retains the same in-range visible point at all 12 angles. This screen omits joint-limited IK, depth occlusions and path-level collisions. A successful public-vision door-closing trajectory remains pending.
