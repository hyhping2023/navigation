"""Read-only USD diagnosis; no navigation or model execution."""
from pxr import Usd,UsdPhysics
from pathlib import Path
import json
root=Path('/data2/share/huangyehua/navigation')
stage=Usd.Stage.Open(str(root/'classroom_scene/maps/scanned_kitchen_v1/navigation.usda'))
scenes=[];owners=[]
for prim in stage.Traverse():
    if prim.IsA(UsdPhysics.Scene):
        scenes.append(dict(path=str(prim.GetPath()),children=[str(c.GetPath()) for c in prim.GetChildren()],
            attrs={a.GetName():str(a.Get()) for a in prim.GetAttributes()}))
    for rel in prim.GetRelationships():
        if 'simulationOwner' in rel.GetName():owners.append(dict(path=str(rel.GetPath()),targets=[str(p) for p in rel.GetTargets()]))
out=root/'classroom_scene/evaluations/kitchen20_v4_operable_20261112_v5/physics_scene_diagnosis.json'
out.write_text(json.dumps(dict(scenes=scenes,owners=owners,scope='read_only_USD'),indent=2)+'\n')
print(out)
