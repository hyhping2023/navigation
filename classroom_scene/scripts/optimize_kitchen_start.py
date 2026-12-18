"""Build and check the blackboard-centre start condition without changing the map.

Original cases and navigation results stay immutable. Geometry checking uses
OpenUSD on the simulation host; building and registration use plain Python.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
MAP = ROOT / 'classroom_scene/maps/scanned_kitchen_v1'
TASK = ROOT / 'classroom_scene/tasks/scanned_kitchen_blackboard_v2'
OUT = ROOT / 'classroom_scene/evaluations/kitchen20_blackboard_start_20261109_v1'
REVISION = 'scanned-kitchen20-v2'
REGISTRATION_FILES = ['AGENTS.md', 'classroom_scene/current_evaluation.json',
    'classroom_scene/scene_manifest.json', 'classroom_scene/index.html',
    'depth_method/README.md', 'depth_method/scripts/current_scene_evaluation.py']


def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p, d):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, ensure_ascii=False, indent=2) + '\n')


def build():
    TASK.mkdir(parents=True, exist_ok=False)
    OUT.mkdir(parents=True, exist_ok=False)
    for name in REGISTRATION_FILES:
        dest = OUT / 'registration_before' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, dest)
    layout, parent = read(MAP / 'layout.json'), read(MAP / 'cases20.json')
    board = layout['anchors']['blackboard']
    centre_x = (board['minimum_m'][0] + board['maximum_m'][0]) / 2
    old_region = parent['start_region_room_xy_m']
    delta_x = centre_x - (old_region[0][0] + old_region[1][0]) / 2
    suite = copy.deepcopy(parent)
    suite.update(revision=REVISION, parent_suite=parent['revision'],
        parent_cases=str((MAP / 'cases20.json').relative_to(ROOT)),
        parent_cases_sha256=sha(MAP / 'cases20.json'),
        start_region_room_xy_m=[[x + delta_x, y] for x, y in old_region],
        start_condition=dict(label='黑板中心前随机启动区',
            method='Rigid translation of all original random samples; no redraw or yaw change',
            translation_room_xy_m=[delta_x, 0], blackboard_centre_room_x_m=centre_x,
            setup_and_scoring_only=True, policy_receives_start_coordinates=False),
        groups={'blackboard_center_random_cold_start': 8, 'station_transfer_continuous_session': 12},
        native_certification_receipt=str((OUT / 'setup_check/native_preflight.json').relative_to(ROOT)),
        navigation_runs=0)
    suite.pop('native_certification_complete', None)
    changes = []
    for before, after in zip(parent['cases'], suite['cases']):
        after['start_room_xy_m'][0] += delta_x
        after['start_xy'] = [3.17 - after['start_room_xy_m'][0], 6.25 - after['start_room_xy_m'][1]]
        if not after['source_station']:
            after['group'] = 'blackboard_center_random_cold_start'
        station = before['source_station'] or before['target']
        arrival = parent['station_definitions_eval_only'][station]['room_arrival_xy']
        old_d = math.dist(before['start_room_xy_m'], arrival)
        new_d = math.dist(after['start_room_xy_m'], arrival)
        changes.append(dict(id=after['id'], before_room_xy_m=before['start_room_xy_m'],
            after_room_xy_m=after['start_room_xy_m'], yaw_unchanged=True,
            first_station=station, old_straight_distance_m=old_d,
            new_straight_distance_m=new_d, straight_distance_reduction_m=old_d-new_d,
            estimated_savings_at_0_12_m_s=(old_d-new_d)/.12))
    write(TASK / 'cases20.json', suite)
    write(TASK / 'start_comparison.json', dict(parent_suite=parent['revision'], revision=REVISION,
        old_region_room_xy_m=old_region, new_region_room_xy_m=suite['start_region_room_xy_m'],
        translation_room_xy_m=[delta_x, 0], cases=changes,
        distances_are_straight_line_setup_estimates_not_planned_routes=True,
        navigation_runs=0, measured_time_savings=None))
    write(OUT / 'build_receipt.json', dict(revision=REVISION, cases=20,
        old_cases_sha256=sha(MAP/'cases20.json'), new_cases_sha256=sha(TASK/'cases20.json'),
        original_map_and_suite_sha256=read(OUT/'registration_before/classroom_scene/current_evaluation.json')['map_and_suite_sha256'],
        changes=['all_initial_x_positions', 'initial_condition_group_name'],
        yaw_target_source_score_budget_and_scene_unchanged=True,
        navigation_runs=0, semantic_model_calls=0))
    (OUT / 'source').mkdir()
    shutil.copy2(Path(__file__), OUT / 'source' / Path(__file__).name)
    print(json.dumps(dict(built=str(TASK), revision=REVISION, translation_m=delta_x)))


def geometry():
    import numpy as np
    from pxr import Usd
    from design_scanned_kitchen_corner import room_triangles, intersections
    suite, layout = read(TASK/'cases20.json'), read(MAP/'layout.json')
    region = np.asarray(suite['start_region_room_xy_m'])
    lower = [region[0,0]-.51, region[0,1]-.51, .02]
    upper = [region[1,0]+.51, region[1,1]+.51, 1.15]
    stage = Usd.Stage.Open(str(MAP/'environment_isaac_sim.usda'))
    assert stage and not stage.GetCompositionErrors()
    triangles, owners = room_triangles(stage, stage.GetPrimAtPath('/World/KitchenRoomFrame'))
    hits = intersections(triangles, owners, lower, upper, epsilon=0)
    assert not hits, hits[:5]
    for obj in layout['objects']:
        assert not (np.all(np.asarray(obj['maximum_m']) > lower) and
                    np.all(np.asarray(obj['minimum_m']) < upper)), obj['id']
    floor = np.asarray([t for t,o in zip(triangles,owners)
        if '/Floor___' in o and np.max(abs(t[:,2])) < 1e-5])
    points = np.unique(np.round(floor[:,:,:2].reshape(-1,2),6),axis=0)
    width,height = layout['room']['size_xy_m']
    assert len(floor)==2 and points.shape==(4,2)
    assert np.allclose(points, [[0,0],[0,height],[width,0],[width,height]],atol=2e-5)
    common=set(map(tuple,np.round(floor[0,:,:2],6))) & set(map(tuple,np.round(floor[1,:,:2],6)))
    assert len(common)==2
    shared=np.asarray(list(common))
    assert np.allclose(abs(shared[1]-shared[0]),[width,height],atol=2e-5)
    u,v=floor[:,1,:2]-floor[:,0,:2],floor[:,2,:2]-floor[:,0,:2]
    areas=abs(u[:,0]*v[:,1]-u[:,1]*v[:,0])/2
    assert abs(areas.sum()-width*height)<1e-4
    assert lower[0]>0 and lower[1]>0 and upper[0]<width and upper[1]<height
    result=dict(passed=True,scope='Entire start region USD mesh clearance and original continuous support; not navigation acceptance',
        revision=REVISION,cases_sha256=sha(TASK/'cases20.json'),scene_sha256=sha(MAP/'navigation.usda'),
        entire_start_region_clear=True,start_region_room_xy_m=region.tolist(),
        tested_enclosing_region_room_bounds_m=[lower,upper],tested_room_triangles=len(triangles),
        region_surface_intersections=hits,furniture_enclosures_outside_region=True,
        support_rectangular_top_triangles=2,support_rectangle_area_m2=float(areas.sum()),
        floor_mesh_holes_filled=False,full_turn_enclosing_radius_with_65mm_padding_m=
        suite['rotation_contract']['full_turn_enclosing_radius_with_65mm_padding_m'],
        supported_cases=20,native_per_case_recheck_required=True,navigation_runs=0,semantic_model_calls=0)
    write(TASK/'geometry_preflight.json',result)
    print(json.dumps(dict(passed=True,tested_room_triangles=len(triangles),start_region=region.tolist())))


def validate():
    old, new = read(MAP/'cases20.json'), read(TASK/'cases20.json')
    dx=new['start_condition']['translation_room_xy_m'][0]
    assert len(new['cases'])==20 and len({c['id'] for c in new['cases']})==20
    assert new['seed']==old['seed'] and new['protocol']==old['protocol']
    assert new['station_definitions_eval_only']==old['station_definitions_eval_only']
    assert new['scene']==old['scene'] and new['environment']==old['environment']
    assert new['rotation_contract']==old['rotation_contract']
    changed={'start_room_xy_m','start_xy','group'}
    for before,after in zip(old['cases'],new['cases']):
        assert {k:v for k,v in before.items() if k not in changed}=={k:v for k,v in after.items() if k not in changed}
        assert math.isclose(after['start_room_xy_m'][0]-before['start_room_xy_m'][0],dx,abs_tol=1e-12)
        assert after['start_room_xy_m'][1]==before['start_room_xy_m'][1]
        assert after['start_xy']==[3.17-after['start_room_xy_m'][0],6.25-after['start_room_xy_m'][1]]
    receipts=read(OUT/'build_receipt.json')
    for name,digest in receipts['original_map_and_suite_sha256'].items():
        if name=='depth_method/scripts/current_scene_evaluation.py':continue
        assert sha(ROOT/name)==digest, name
    geom=read(TASK/'geometry_preflight.json');native=read(OUT/'setup_check/native_preflight.json')
    assert geom['passed'] and native['passed'] and native['case_count']==20
    assert native['cases_sha256']==geom['cases_sha256']==sha(TASK/'cases20.json')
    assert native['suite_revision']==new['revision']
    assert native['scene_sha256']==geom['scene_sha256']==sha(MAP/'navigation.usda')
    assert {r['id'] for r in native['cases']}=={c['id'] for c in new['cases']}
    assert all(r['passed'] and r['support_verified'] and not r['environment_overlap_hits'] and
        r['rotation_headings']==181 for r in native['cases'])
    write(OUT/'condition_validation.json',dict(passed=True,independent_cases_checked=20,
        unchanged_original_registered_assets=True,unchanged_case_yaw_goals_scoring_budgets=True,
        native_receipt_bound_to_new_cases=True,navigation_runs=0,semantic_model_calls=0))
    print(json.dumps(dict(passed=True,cases=20,navigation_runs=0)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['build','geometry','validate'],required=True)
    {'build':build,'geometry':geometry,'validate':validate}[parser.parse_args().mode]()
