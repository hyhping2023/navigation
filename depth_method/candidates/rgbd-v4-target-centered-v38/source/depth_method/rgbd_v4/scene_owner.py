"""Consolidate redundant imported Scene declarations in the session layer.

No body, collider, transform, material or source layer is removed or edited.
Unknown ownership or a Scene containing geometry is rejected before motion.
"""
import numpy as np

def scene_plan(records,owner_targets,primary='/World/PhysicsScene'):
    by_path={r['path']:r for r in records}
    if primary not in by_path:raise ValueError('Explicit primary PhysicsScene required')
    reference=by_path[primary]
    for r in records:
        if r['children']:raise ValueError('PhysicsScene containing children cannot be disabled')
        if not np.allclose(r['gravity'],reference['gravity'],rtol=0,atol=1e-5):
            raise ValueError('Conflicting physics scenes cannot be consolidated')
    if any(t not in by_path for targets in owner_targets for t in targets):
        raise ValueError('Foreign physics owner cannot be reassigned')
    return sorted(p for p in by_path if p!=primary)

def prepare(stage,primary='/World/PhysicsScene'):
    from pxr import UsdPhysics,Sdf
    if stage.GetEditTarget().GetLayer()!=stage.GetSessionLayer():
        raise ValueError('Physics ownership must be a session-only edit')
    records=[];bodies=[];owners=[]
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene):
            scene=UsdPhysics.Scene(prim)
            gravity=np.asarray(scene.GetGravityDirectionAttr().Get(),float)*scene.GetGravityMagnitudeAttr().Get()
            records.append(dict(path=str(prim.GetPath()),children=[str(p.GetPath()) for p in prim.GetChildren()],gravity=gravity.tolist()))
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.HasAPI(UsdPhysics.CollisionAPI):
            bodies.append(prim)
            rel=prim.GetRelationship('physics:simulationOwner')
            owners.append([str(p) for p in rel.GetTargets()] if rel else [])
    disabled=scene_plan(records,owners,primary)
    for path in disabled:stage.GetPrimAtPath(path).SetActive(False)
    for prim in bodies:prim.CreateRelationship('physics:simulationOwner').SetTargets([Sdf.Path(primary)])
    actual=[str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
    if actual!=[primary]:raise RuntimeError('Physics ownership is not unique')
    return dict(passed=True,primary=primary,deactivated_redundant_scene_paths=disabled,
        active_scenes=actual,explicit_owner_prims=len(bodies),original_scenes=records,
        session_only=True,geometry_changed=False,source_layers_modified=False)
