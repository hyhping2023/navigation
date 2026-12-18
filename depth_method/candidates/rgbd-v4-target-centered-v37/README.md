Independent v37 architecture candidate, based on frozen v36. Default v17 unchanged.
One graph-anchored parking goal is used by routing, body recovery and continuation.
The stopped observation commits either a measured front-extent centre or an explicitly labelled, frozen mask-depth fallback before changing task phase.
One current same-frame measurement feeds geometry and identity. Original numeric settings, map, sensor fusion and body/all-braking checks remain.
Current core and basin behavior are separate; historical controllers remain unchanged regression inputs. Current profile is flat. Each backend is constructed once.
Archive schema navigation_diagnostics_shared_fields_v1 is lossless. Use rgbd_v4.navigation_diagnostics.read_decisions, or python -m rgbd_v4.navigation_diagnostics --input decisions.jsonl --output decisions_expanded.jsonl for legacy tools. Actuator packets retain their full original format.
This implementation has no new navigation execution yet. No realtime/hardware claim.
