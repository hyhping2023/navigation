"""Retain the complete native lease replay; planning/arrival audited separately."""
from pathlib import Path
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
old=ROOT/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v27_20261117_v1/audit_tools/replay_v27_leases.py'
text=old.read_text().replace('rgbd-v4-target-centered-dev-v27','rgbd-v4-target-centered-dev-v29')
text=text.replace('    from route_provenance import RouteAudit\n    route_audit=RouteAudit(config)\n','')
text=text.replace('            route_audit.update(decision,checker)\n','')
start=text.index('    route_result=route_audit.result()\n');end=text.index('    report = dict(',start)
text=text[:start]+text[end:]
text=text.replace("scope='Nav3D_frozen_causal_lease_and_all_early_braking_replay',",
    "scope='Nav3D_frozen_causal_lease_and_all_early_braking_replay',planning_selection_and_arrival_audited_separately=True,")
(OUT/'audit_native_leases.py').write_text(text)
print(OUT/'audit_native_leases.py')
