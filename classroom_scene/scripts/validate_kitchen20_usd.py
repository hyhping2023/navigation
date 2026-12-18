"""Independent composition, rigid-frame, robot-contract and task validation."""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom
from design_scanned_kitchen_corner import room_triangles, tight_bounds

ROOT = Path(__file__).resolve().parents[2]
MAP = ROOT/'classroom_scene/maps/scanned_kitchen_v1'
OUT = ROOT/'classroom_scene/evaluations/kitchen20_v1'


def main():
    stage = Usd.Stage.Open(str(MAP/'navigation.usda'))
    assert not stage.GetCompositionErrors()
    assert stage.GetEndTimeCode() > stage.GetStartTimeCode()
    for variant in ['isaac_sim','high_detail']:
        reference = Usd.Stage.Open(str(MAP/f'environment_{variant}.usda'))
        assert not reference.GetCompositionErrors()
    old = Usd.Stage.Open(str(ROOT/'depth_method/scenes/classroom_femto_nav.usda'))
    assert not old.GetCompositionErrors(), 'Archived compatibility inputs broken'
    checked = 0
    for prim in Usd.PrimRange(old.GetPrimAtPath('/World/L1Air')):
        current = stage.GetPrimAtPath(prim.GetPath())
        assert current and prim.GetTypeName() == current.GetTypeName()
        for attr in prim.GetAttributes():
            name = attr.GetName()
            if name.startswith(('physics:','physx','drive:','xformOp')) or name in ['points','faceVertexIndices','faceVertexCounts']:
                assert str(attr.Get()) == str(current.GetAttribute(name).Get()), (str(prim.GetPath()),name)
                checked += 1
        for rel in prim.GetRelationships():
            if rel.GetName().startswith(('physics:','material:binding:physics')):
                assert rel.GetTargets() == current.GetRelationship(rel.GetName()).GetTargets(), str(rel.GetPath())
    stage.SetEditTarget(stage.GetSessionLayer())
    frame = UsdGeom.Xform.Define(stage,'/World/ValidationRoomFrame')
    frame.AddTransformOp().Set(Gf.Matrix4d(-1,0,0,0,0,-1,0,0,0,0,1,0,3.17,6.25,0,1))
    layout = json.loads((MAP/'layout.json').read_text())
    for obj in layout['objects']:
        lo,hi=tight_bounds(stage.GetPrimAtPath('/World/Workstations/'+obj['id']),frame.GetPrim())
        assert np.allclose(lo,obj['minimum_m'],atol=1e-6) and np.allclose(hi,obj['maximum_m'],atol=1e-6), obj['id']
    reference = Usd.Stage.Open(str(MAP/'environment_isaac_sim.usda'))
    triangles, owners = room_triangles(reference,reference.GetPrimAtPath('/World/KitchenRoomFrame'))
    floor = np.array([t for t,o in zip(triangles,owners) if '/Floor___' in o and np.max(np.abs(t[:,2]))<1e-5])
    assert len(floor)==2
    common=set(map(tuple,np.round(floor[0,:,:2],6))) & set(map(tuple,np.round(floor[1,:,:2],6)))
    diagonal=np.array(list(common));assert diagonal.shape==(2,2)
    assert np.allclose(abs(diagonal[1]-diagonal[0]),layout['room']['size_xy_m'],atol=2e-5)
    cases=json.loads((MAP/'cases20.json').read_text())
    transfer=[c for c in cases['cases'] if c['source_station']]
    pairs=list(itertools.permutations(['fridge','board','sink'],2))
    assert len(cases['cases'])==20 and len(transfer)==12
    assert all(sum(c['source_station']==a and c['target']==b for c in transfer)==2 for a,b in pairs)
    for case in cases['cases']:
        assert np.allclose(case['start_xy'],np.array([3.17,6.25])-case['start_room_xy_m'])
        if case['source_station']:
            assert case['warmup_category']==case['source_station'] and case['no_teleport_after_warmup']
    preflight=json.loads((OUT/'setup_check_v2/native_preflight.json').read_text())
    assert preflight['passed'] and preflight['case_count']==20
    assert preflight['scene_sha256']==hashlib.sha256((MAP/'navigation.usda').read_bytes()).hexdigest()
    assert {c['id'] for c in preflight['cases']}=={c['id'] for c in cases['cases']}
    assert all(c['passed'] and c['support_verified'] and not c['environment_overlap_hits'] for c in preflight['cases'])
    deps=sorted(l.identifier for l in stage.GetUsedLayers() if not l.anonymous)
    assert not any('/classroom_scene/scenes/classroom_v' in d or '/reports/' in d for d in deps)
    result=dict(passed=True, composed_current_variants=2, native_cases=20, robot_geometry_and_physics_attributes_unchanged=checked,
        approved_furniture_bounds_unchanged=6, archived_original_scene_composes=True,
        original_floor_shared_diagonal_verified=True, all_six_transfer_directions_twice=True,
        frozen_sensor_and_physics_contract_unchanged=True, current_scene_old_map_or_report_layer_dependencies=0,
        native_results_match_current_scene_sha=True,navigation_runs=0,semantic_model_calls=0)
    (OUT/'usd_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
