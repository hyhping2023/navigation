# Kitchen benchmark private evaluator

The evaluator scores the 17 core tasks and the two conditional sink tasks in `DESIGN.md`. A scored episode needs the measured settled reset at tick 0 and every subsequent physics tick through termination. Synthetic fixtures exercise the implementation. Physical release gates for the robot, contacts, reach, camera and fixtures are tracked separately.

## Running the evaluator

From the benchmark directory, supply a single instance JSON produced by `tasks/manifest.py instance` and the matching private trace. A numerical zero score is a valid result. Missing or inconsistent evidence returns `valid=false`, `first_failure="invalid_evidence"` and CLI exit code 2.

```sh
python3 -m scoring.manifest_adapter manifest.json evaluator-trace.json --calibration fixture-geometry.json
```

The Python interface is `scoring.manifest_adapter.score_manifest(manifest, trace, calibration=None)`. The lower-level `scoring.scorer.score(task_id, config, frames)` accepts normalized private semantic IDs and candidate thresholds. Use `score_manifest` with runtime data. It joins instance and physical initialization IDs, requires the exact movable inventory including distractors, maps painted regions and orientations, and checks the applicable sensor capabilities before scoring.

The private trace envelope contains these fields.

| Field | Value |
| --- | --- |
| `schema` | `kitchen-evaluator-v1` |
| `instance_id`, `physical_id` | Exact values from the private reset instance |
| `physics_hz` | 60 |
| `capabilities` | Explicit Boolean evidence capabilities |
| `frames` | Ordered private frames with consecutive integer ticks starting at 0 |

All tasks require measured `contact_shapes`, `support_contacts`, `rigid_geometry`, `rigid_twist`, `hand_relative_speed`, and `safety_monitor`. Pad-dependent tasks P1, P2, U5, C, F, T5, L1–L3 and the U3 open variant additionally require `pad_patches`. C and L3 require `blade_reference`. All fridge tasks including U3 require `passive_door`. The acquisition backend owns these flags. A configured contact callback or an inferred finger surface alone does not establish calibration. Persistent sleeping contacts need an active-pair cache which removes separated pairs.

The optional calibration JSON supplies the measured `door_clear_angle_rad` for hinge tasks that use a threshold opening angle. U3-close uses the 5° closure rule. All fridge tasks except U3 open also require `front_y`, the measured opening plane with +y outward, and `fridge_cavity`, an axis-aligned certified usable interior volume. U3 open, F, T5 and L1 also require `handle_shape_verified: true` for the actual handle patch. S1 and S2 require `basin_bottom_verified: true` and `sink_basin`, an inscribed interior volume whose upper z is the rim. Each volume is `[[xmin,ymin,zmin],[xmax,ymax,zmax]]` in kitchen-layout metres. Calibration is specific to the evaluated asset/fixture version. Candidate hinge location, external appliance bounds and complete sink bounds cannot establish these values.

## Building a frame from physics

```python
from scoring.live import make_frame

frame = make_frame(
    tick, states, contacts, door, manifest,
    hand_geometry=hand_geometry, violations=violations, collider_ids=collider_ids,
)
```

All measured poses and vectors use the kitchen layout frame, axes and SI units. Rigid-state keys are the exact layout prop or SDK rigid-link IDs. Each value has `xyz`, `quat_xyzw`, `lin` and `ang`. The velocity reference is the rigid origin unless an explicit `com_xyz` supplies the reference used by the simulator. Door readings are `{"angle": rad, "speed": rad_per_s}`. Non-hinge tasks can pass `None`.

Each active contact contains full collider paths `a,b`, a measured 3-D `point`, a unit `normal` pointing from b toward a, and nonnegative impulse magnitude `impulse`. The collector may set `a_id,b_id` per point to distinguish top and underside, handle and panel, and different patches of a merged collision mesh. `collider_ids` supplies exact path-level overrides for shapes with a single meaning. The active contact stream and the task-specific safety monitor supply separate evidence. `violations` is the measured list for this tick and may include drop, forbidden contact or runtime safety termination.

`hand_geometry` maps the three rigid links on each side to their local collision vertices and `role` (`left.palm`, `left.finger1`, `left.finger2` and right equivalents). The palm link supplies the hand twist. Each calibrated finger pad adds `pad={center,normal,u,half,tolerance}`. The first three entries are local three-vectors, `normal` and in-plane `u` are orthonormal, `half` lists the two half-widths in metres and `tolerance` is the admitted normal-plane distance. An unclassified finger contact remains a finger contact. Full contact pairs and qualified pad points allow both pushing and grip-specific tasks to use the same measurements.

`make_frame` maps the authored prop colliders and `round-hull32-v1` kitchen collision proxy dimensions. Cylinder and cone envelopes use the cooked 32-point rims. Tomato uses a conservative circumscribed polyhedron. The knife envelope includes the actual asymmetric blade and handle children. Its directed axis points toward the handle. `blade_ref` is a fixed point at the middle of the blade’s lower edge. Geometry must be updated and requalified if these assets change.

## Normalized per-tick evidence

| Field | Meaning |
| --- | --- |
| `tick`, `violations` | Physics tick and termination evidence |
| `objects.<layout ID>.position, axis` | Rigid origin and directed world unit axis; bottle axis runs from material base to top |
| `vertices, base` | Complete collision envelope and material base footprint in kitchen coordinates |
| `speed, angular_speed` | Linear and angular speed magnitudes |
| `supports, base_supports` | Supporting entities and the subset supporting the material base |
| `relative_speed.left/right` | Maximum measured relative point speed across object vertices against each palm’s transported twist |
| `hands.left/right.vertices` | Combined hand collision envelope vertices in kitchen coordinates |
| `contacts[]` | Unordered shape pair `a,b` and world `point`; distinct pad1/pad2 and knife blade/handle |
| `door`, `objects.Knife_B.blade_ref` | Hinge angle/speed and cutting-edge reference when applicable |

Live support requires a positive measured load and an upward normal component ≥0.5 on the object. Material-base support also requires the contact point within 3 mm of the local base plane. Controlled grasps use both pad patches and hand-relative speed <2 cm/s. Independent holding additionally excludes external support. The normal, base-patch and relative-slip tolerances are development settings pending contact calibration.

The scorer computes 1 s holds across at least 60 actual time intervals (61 consecutive samples), and the 0.25 s handoff across 15 intervals. Before scoring an episode, confirm tick zero corresponds to the declared settled initialization. The full 3-D envelope must lie inside the cabinet/volume, while surface marks test the projected footprint. Stable goals require speed <2 cm/s and angular speed <5°/s. Whole-task success checks the joint final state and required history. The result reports named `stages` with tick, time and roles where applicable. `null` means the stage lacks a qualifying event. The first terminal safety event or invariant violation takes priority over an incomplete goal in `first_failure`.

Policy observations and actions have a separate interface. Keep all IDs, calibration truth, collider information, poses, stage events and scores in the evaluator process and its private logs.

## Regression suite

From the workspace root:

```sh
python3 -m unittest discover -s kitchen_benchmark/scoring -t .
```

Fixtures test all 19 positive task cases, both U3 variants, interrupted holds and transfers, role/identity errors, tool-contact position and direction, missed safety conditions, sink-rim and table support, spatial thresholds, stale or incomplete traces, live contact conversion, and stationary variants generated by the actual reset manifest.
