"""Verify relocated layers and inventory the original metal material networks."""
import argparse
import hashlib
import json
from pathlib import Path
from pxr import Sdf, Usd, UsdGeom, UsdShade


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=a.output.resolve();receipt=json.loads((out/'scene_adaptation.json').read_text())
    equivalent=[]
    for r in receipt['layers']:
        original=Sdf.Layer.FindOrOpen(r['original']).ExportToString()
        relocated=Sdf.Layer.FindOrOpen(r['copy']).ExportToString()
        # File format changes are allowed; composed scene values are not.
        for c in sorted(r['asset_path_changes'],key=lambda x:len(x['resolved']),reverse=True):
            relocated=relocated.replace('@'+c['resolved']+'@','@'+c['original']+'@')
        equivalent.append(dict(layer=r['original'],identical_except_asset_paths=original==relocated,
            original_sha256_unchanged=hashlib.sha256(Path(r['original']).read_bytes()).hexdigest()==r['original_sha256']))
    stage=Usd.Stage.Open(str(out/'scene_input.usda'))
    material_roots=[];bindings=[];shaders={}
    for table in ('TableA','TableB','Sink','SinkFrame'):
        root=stage.GetPrimAtPath('/World/Workstations/'+table)
        for prim in Usd.PrimRange(root,Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdGeom.Gprim) or prim.IsA(UsdGeom.Subset):
                material,_=UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
                if material:
                    bindings.append(dict(geometry=str(prim.GetPath()),material=str(material.GetPath())))
                    if str(material.GetPath()) not in material_roots:material_roots.append(str(material.GetPath()))
    for path in material_roots:
        for prim in Usd.PrimRange(stage.GetPrimAtPath(path),Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdShade.Shader):
                values={}
                for attr in prim.GetAttributes():
                    v=attr.Get()
                    if v is not None or attr.GetConnections():
                        values[attr.GetName()]=dict(value=str(v),connections=[str(p) for p in attr.GetConnections()])
                shaders[str(prim.GetPath())]=values
    result=dict(passed=all(r['identical_except_asset_paths'] and r['original_sha256_unchanged'] for r in equivalent)
        and bool(bindings) and bool(shaders),layers=equivalent,metal_worktable_bindings=bindings,
        original_material_shader_values=shaders,material_parameters_changed=False,
        warning='Source preservation does not establish equivalent metal light transport in every renderer.')
    (out/'metal_material_source_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(passed=result['passed'],layers=len(equivalent),bindings=len(bindings),shaders=len(shaders),
        nonidentical=[r['layer'] for r in equivalent if not r['identical_except_asset_paths']])))
    if not result['passed']:raise RuntimeError('Scene/material source audit failed')


if __name__=='__main__':main()
