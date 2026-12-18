"""Check live registration and reject stale task/clearance receipts before motion."""
import copy
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'depth_method/scripts'))
import run_v2final as final
import current_scene_evaluation as current


def main():
    out=ROOT/'classroom_scene/evaluations/kitchen20_blackboard_start_20261109_v1'
    selected,cases=current.verify_current(final)
    assert selected['selected_suite']==cases['revision']=='scanned-kitchen20-v2'
    assert len(cases['cases'])==20 and selected['navigation_runs']==0
    records=[dict(check='live_registered_v2_manifest_and_native_receipt',passed=True)]
    real_read=current.read

    def reject(name,path,change):
        def substitute(p):
            result=real_read(p)
            if p.resolve()==path.resolve():
                result=copy.deepcopy(result);change(result)
            return result
        with patch.object(current,'read',side_effect=substitute):
            try: current.verify_current(final)
            except ValueError as error:
                records.append(dict(check=name,passed=True,rejected=str(error)))
            else: raise AssertionError('Did not reject '+name)

    selection_path=ROOT/'classroom_scene/current_evaluation.json'
    reject('old_map_bundled_cases_cannot_replace_v2',selection_path,
        lambda d:d.update(cases='classroom_scene/maps/scanned_kitchen_v1/cases20.json'))
    reject('suite_revision_mismatch',ROOT/selected['cases'],lambda d:d.update(revision='scanned-kitchen20-v1'))
    reject('unregistered_case_input',selection_path,
        lambda d:d['map_and_suite_sha256'].pop(selected['cases']))
    reject('failed_region_clearance',ROOT/selected['geometry_preflight'],lambda d:d.update(passed=False))
    reject('wrong_region_geometry',ROOT/selected['geometry_preflight'],
        lambda d:d.update(start_region_room_xy_m=[[7.9,1.15],[8.75,2.05]]))
    reject('stale_native_cases_hash',ROOT/selected['setup_preflight'],lambda d:d.update(cases_sha256='0'*64))
    reject('native_case_has_environment_collision',ROOT/selected['setup_preflight'],
        lambda d:d['cases'][0].update(environment_overlap_hits=['/World/Room/fake_obstacle']))
    reject('native_support_missing',ROOT/selected['setup_preflight'],
        lambda d:d['cases'][0].update(support_verified=False))
    reject('native_case_missing',ROOT/selected['setup_preflight'],lambda d:d['cases'].pop())
    prepared=out/'prepared_suite'
    setup=real_read(prepared/'setup_manifest.json')
    assert setup==cases
    assert real_read(prepared/'experiment.json')['evaluation_suite']==cases['revision']
    override=real_read(prepared/'scene_input_override.json')
    layer=prepared/'input_workspace/depth_method/scenes/classroom_femto_nav.usda'
    assert not layer.is_symlink() and layer.read_text()==current.scene_input_content(Path(cases['scene']))
    records.append(dict(check='prepared20_matches_selected_v2_and_absolute_scene_wrapper',passed=True))
    try: current.native(final,prepared,None,4,6)
    except ValueError as error:
        assert 'all_checks' in str(error)
        records.append(dict(check='new_start_condition_does_not_bypass_engineering_gate',passed=True,rejected=str(error)))
    else: raise AssertionError('Missing engineering receipt accepted')
    result=dict(passed=True,checks=records,check_count=len(records),
        scope='Input-adapter integration and fault injection; not full policy all_checks or navigation',
        navigation_runs=0,semantic_model_calls=0)
    (out/'input_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(passed=True,checks=len(records),navigation_runs=0)))


if __name__=='__main__':main()
