"""Verify ownership session edits preserve every non-scene property."""
from pathlib import Path
import hashlib,json,sys
from pxr import Usd,UsdPhysics
ROOT=Path('/data2/share/huangyehua/navigation')
sys.path.insert(0,str(ROOT/'depth_method/candidates/rgbd-v4-target-centered-v17/source/depth_method'))
from rgbd_v4.scene_owner import prepare
stage=Usd.Stage.Open(str(ROOT/'classroom_scene/maps/scanned_kitchen_v1/navigation.usda'))
def properties():
    digest=hashlib.sha256();count=0
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene):continue
        digest.update(str((str(prim.GetPath()),prim.GetTypeName())).encode())
        for attr in prim.GetAttributes():
            digest.update(str((attr.GetName(),str(attr.Get()))).encode());count+=1
        for rel in prim.GetRelationships():
            if rel.GetName()!='physics:simulationOwner':digest.update(str((rel.GetName(),rel.GetTargets())).encode())
    return dict(sha256=digest.hexdigest(),attribute_count=count)
layers={l.identifier:hashlib.sha256(l.ExportToString().encode()).hexdigest() for l in stage.GetUsedLayers()}
before=properties();stage.SetEditTarget(stage.GetSessionLayer());receipt=prepare(stage);after=properties()
assert before==after
assert all(hashlib.sha256(l.ExportToString().encode()).hexdigest()==layers[l.identifier] for l in stage.GetUsedLayers() if l!=stage.GetSessionLayer())
receipt.update(non_scene_properties_before=before,non_scene_properties_after=after,all_source_layers_unchanged=True)
out=ROOT/'classroom_scene/evaluations/kitchen20_v4_operable_20261112_v6'
(out/'physics_owner_offline_audit.json').write_text(json.dumps(receipt,indent=2)+'\n')
(out/'physics_owner_session_overlay.usda').write_text(stage.GetSessionLayer().ExportToString())
print(json.dumps(receipt))
