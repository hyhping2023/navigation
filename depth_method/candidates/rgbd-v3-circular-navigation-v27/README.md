# rgbd-v3 circular navigation v27 development

Near-field stationary RGB-D observations establish one source-anchored docking reference. The approach retains its target centre and heading; subsequent semantics confirm identity and fresh depth checks the current support plane. Missing or contradictory range stops motion; three independent consistent plane contradictions request recovery. Original sources/times, keyframe correction, live obstacle checks, native leases and all early braking remain intact.

Stage-two candidate observation now obeys the same clearance speed cap as other transit branches. Tracking, remaining-path obstruction and motion obstruction receive distinct diagnostics.

Development candidate only. Native validation and all prior failures are recorded separately; default rgbd-v2final and radar v8final remain unchanged.

The current plane is reconstructed from the exact source whose original time and sequence are validated, without calling a candidate selector that can substitute an older retained support.

Initial reference fusion also binds both the actual chosen support plane and the actual target centre/extent. The oldest contributing observation governs geometry age; new semantics never refresh either component.

A same-goal tracking or map recovery retains the same source-anchored target reference for up to its original 60-second lifetime. Confirmed target contradictions, expiry, or a new task require a new reference. Candidate-observation speed is capped before the original native certificate, avoiding a second certification of a superseded command.
