"""Stage-2 evidence export with explicit candidate certification state."""
import json
import numpy as np
from .inference import save_map_snapshot as legacy_snapshot


def save_map_snapshot(policy,path,sequence):
    legacy_snapshot(policy,path,sequence)
    with np.load(path) as saved:
        arrays={k:saved[k] for k in saved.files}
    assessment=policy.assess_goal()
    arrays.update(goal_certification_state=np.array(assessment['status']),
                  goal_endpoint_certified=np.array(assessment['status']=='certified_endpoint'),
                  goal_route_certified=np.array(False),
                  goal_assessment_json=np.array(json.dumps(assessment)),
                  stage2_guidance_path=np.asarray([] if policy.route is None else policy.route['path']),
                  policy_revision=np.array(policy.settings['revision']))
    np.savez_compressed(path,**arrays)
