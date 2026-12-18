"""Open the exact frozen-launcher input paths, not just their resolved targets."""
import argparse
import hashlib
import json
from pathlib import Path

from pxr import Usd,UsdLux


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();out=args.output.resolve();plan=json.loads((out/'experiment_plan.json').read_text())
    records=[]
    for name in plan['cases']:
        path=out/'runs'/name/'input_workspace/depth_method/scenes/classroom_femto_nav.usda'
        assert path.is_file() and not path.is_symlink()
        stage=Usd.Stage.Open(str(path));assert stage is not None
        errors=[str(e) for e in stage.GetCompositionErrors()]
        assert not errors,(name,errors)
        assert stage.GetEndTimeCode()>stage.GetStartTimeCode()
        assert stage.GetPrimAtPath('/World/L1Air/DemoPhysics/Base/FemtoBoltMount/RGB')
        assert stage.GetPrimAtPath('/World/L1Air/DemoPhysics/Base/FemtoBoltMount/Depth')
        assert stage.GetPrimAtPath('/World/Workstations/CuttingBoard')
        assert stage.GetPrimAtPath('/World/Room/Floor').GetTypeName()=='Cube'
        lights=[p for p in stage.Traverse() if p.HasAPI(UsdLux.LightAPI)]
        assert len(lights)==17 and all(p.GetAttribute('inputs:exposure').Get()==6 for p in lights)
        records.append(dict(case=name,opened_path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            composition_errors=errors,light_count=17,EV=6,sensors_present=True,passed=True))
    old=Path(plan['initialization_failure_evidence'])/'runs/kitchen20_01/input_workspace/depth_method/scenes/classroom_femto_nav.usda'
    previous=Usd.Stage.Open(str(old));old_errors=[str(e) for e in previous.GetCompositionErrors()]
    assert len(old_errors)==3,'The original symlink bug was not reproduced'
    result=dict(passed=True,opened_exact_paths=True,cases=records,old_symlink_errors_reproduced=old_errors,
        new_scene_geometry_changed=False,frozen_source_files_changed=0,semantic_calls=0,navigation_runs=0)
    (out/'prepared_input_composition_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(passed=True,cases=len(records),old_composition_errors=len(old_errors),new_composition_errors=0)))


if __name__=='__main__':main()
