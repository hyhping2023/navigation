"""Copy the USD layer closure and remap retired workspace assets for this evaluation only."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from pxr import Sdf, Usd, UsdUtils

OLD = "/data2/share/huangyehua/navigation/"


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    root=args.root.resolve(); out=args.output.resolve(); dest=out/'resolved_scene_layers'
    dest.mkdir(exist_ok=False)
    copied={}; records=[]; missing=[]
    def local(path):
        value=str(path)
        if value.startswith(OLD):return root/value[len(OLD):]
        p=Path(value)
        resolved=str(p.resolve())
        return root/resolved[len(OLD):] if resolved.startswith(OLD) else p.resolve()
    def layer_copy(path):
        path=local(path)
        key=str(path)
        if key in copied:return copied[key]
        layer=Sdf.Layer.FindOrOpen(key)
        if layer is None:raise RuntimeError('Missing USD layer: '+key)
        name=hashlib.sha256(key.encode()).hexdigest()[:16]+'.usdc'
        target=dest/name;copied[key]=str(target)
        clone=Sdf.Layer.CreateNew(str(target))
        clone.TransferContent(layer)
        changes=[]
        def convert(value):
            if not value or '://' in value:return value
            p=local(value if Path(value).is_absolute() else path.parent/value)
            if p.exists():
                replacement=layer_copy(p) if p.suffix.lower() in ('.usd','.usda','.usdc') else str(p)
            else:
                # Built-in MDL modules remain runtime-resolved.
                replacement=value
                if value.startswith(OLD) or p.suffix.lower() not in ('.mdl',):missing.append(dict(layer=key,asset=value,local=str(p)))
            if replacement!=value:changes.append(dict(original=value,resolved=replacement))
            return replacement
        UsdUtils.ModifyAssetPaths(clone,convert)
        clone.Save()
        records.append(dict(original=key,copy=str(target),original_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),asset_path_changes=changes))
        return str(target)
    registration=json.loads((root/'classroom_scene/current_evaluation.json').read_text())
    entry=layer_copy(root/registration['scene_usd'])
    wrapper=out/'scene_input.usda'
    wrapper.write_text('#usda 1.0\n(\n defaultPrim="World"\n metersPerUnit=1\n upAxis="Z"\n timeCodesPerSecond=120\n startTimeCode=0\n endTimeCode=28800\n subLayers=[@'+entry+'@]\n)\n')
    stage=Usd.Stage.Open(str(wrapper))
    errors=[str(x) for x in stage.GetCompositionErrors()]
    result=dict(passed=not errors and not missing,prim_count=len(list(stage.Traverse())),
        composition_errors=errors,missing_assets=missing,layers=records,
        original_layers_edited=False,historical_links_repaired=False,
        changes_scope='asset path relocation in evaluation-only copies; geometry/material/physics values preserved')
    (out/'scene_adaptation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=result['passed'],prims=result['prim_count'],layers=len(records),missing=len(missing),errors=errors)))
    if not result['passed']:raise RuntimeError('Scene closure adaptation incomplete')


if __name__=='__main__':main()
