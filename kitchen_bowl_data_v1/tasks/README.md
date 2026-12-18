# Candidate task manifests

These commands document the retired benchmark. Generating its resets requires the removed layout. The current scene is documented in the [kitchen scene README](../README.md).

Run from the benchmark directory using Python 3.9+ and the adjacent read-only `../kitchen_design_v1` layout and scene layers.

```sh
python3 tasks/manifest.py cards
python3 tasks/manifest.py instance --task P2 --split dev --index 0
python3 tasks/manifest.py generate --output private/candidate-resets
python3 tasks/test_manifest.py
```

The cards command emits the keyed catalogue. The instance command emits one complete evaluator-private reset object. Generation writes four mode-0600 JSONL files plus an index with counts and SHA-256 digests. Record order follows the task catalogue and ascending zero-based index. The importable equivalent is `from tasks.manifest import instance`. A policy receives only the formatted instruction and permitted live observations.

| Split | Per task | Core | Conditional | Use |
|---|---:|---:|---:|---|
| train | 8 | 128 | 16 | Independent candidate training reset families, excluding L2 |
| dev | 8 | 136 | 16 | Engineering and qualification |
| id | 12 | 204 | 24 | In-distribution evaluation candidates |
| shift | 12 | 204 | 24 | Shifted dock and task geometry candidates |

These 752 reset specifications contain requested poses. The simulation records a separate measured post-settle state and its hash after one second at 60 Hz. L2 development resets are for engineering only in the held-out-work-order condition. No manifest authorizes a release or a training run.

## Reset contract

Each row has `schema_version, asset_sha256, task_id, split, index, instance_id, physical_id, initial_family, seed, timeout_s, instruction, roles, frame, dock, objects, regions, door_angle_deg, reset, fixtures, gates`. Identical P1/P2 pairs share their physical-state hash and receiving hand. Frontal left is +x when looking from +y toward the fridge. The diner arrow points toward −x, its right is +y.

The 15 keys in `objects` are the rigid root names under `/World/KitchenFrame/Props`. Each has `position_m`, `orientation_xyzw` and `support`. Transforms are absolute in KitchenFrame. Replace the authored root transform with this pose. Multiplying by the source cucumber/carrot rotation would rotate each twice. The knife root is at the blade/handle seam on its bottom surface. Its actual y extent is [−0.11,+0.18] m. Mesh rays through the 6,952 source quads showed that the full board bounds include a narrow handle. The flat work surface is at z=0.872 m. Version 0.2.2 places board objects and marks in a conservative x=[0.749,0.991], y=[2.100,2.436] m rectangle on that surface and retains the 0.2.1 random stream. The source knife overhang and unsupported cucumber/tomato positions required rearrangement. Cube and cylinder centers are adjusted to meet support tops. The cone can rotate as it settles.

The dock transform uses the CAD chassis floor origin, +x forward. Regions specify a center on the support in metres, full local width and depth, yaw in degrees, RGB reflectance, shape, support name and whether the mark must start empty. A rectangle or circle denotes its outline, the long axis of a line is local +x and an arrow points along local +x. The bottle-polarity collar requested on U1 belongs at its positive local z end.

The generator checks conservative 3-D bounds, including rotated sampled geometry and all distractors, containment on the indicated support, initial clear areas, raised board and closed-cabinet interference, CAD chassis overlap with station footprints and reserved door sweep. It checks source SHA-256 values, unique physical reset hashes and split membership. `static_errors(record)` can repeat geometric checks on a record. These analytic checks do not measure force, rolling/slip during settling, visibility or IK.

The frontal refrigerator search tries 650 candidates on the specified 5 cm lateral/standoff and 0/±10/±20° yaw grid. It retains 89 that clear the conservative chassis and reserved volumes at the sampled perturbation extremes. Even the best balanced nominal dock puts the farther bottle center 1.056 m from its closer shoulder. Slot-dependent records state their measured-by-geometry center distance and compare it against a 0.805 m upper bound from the SDK chain. `range_limited` records are withheld from scoring. This screen uses the bottle center and a finite grid. Continuous access to the handle, opening, grasp, release and withdrawal requires physical validation at each accepted base pose. For S1/S2, mesh-level basin interior/depth, bottom support, visibility and reach are pending.
