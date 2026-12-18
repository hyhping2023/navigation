"""Verify frozen R16 sources, committed scans and its retained baseline."""
import argparse,json
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from rgbnav.evaluation import read_json,write_json,sha256,summarize


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--evaluation',type=Path,required=True);args=parser.parse_args()
    root=args.evaluation.resolve();project=Path(__file__).resolve().parents[1]
    manifest=read_json(root/'manifest.json');summary=summarize(root)
    if summary['status']!='completed':raise ValueError('All ten physical episodes must be committed first')
    changed=[p for p,h in manifest['evaluation_source_sha256'].items() if sha256(project/p)!=h]
    records=[]
    for number,case in enumerate(manifest['cases'],1):
        folder=root/'episodes'/case['id'];record=read_json(folder/'lidar_manifest.json')
        wrong=[];shape_errors=[];times=[];native_counts=[]
        for name,digest in record['sha256'].items():
            if sha256(folder/name)!=digest:wrong.append(name)
            with np.load(folder/name) as data:
                if data['points'].shape!=(500,3) or data['ranges_m'].shape!=(500,) or not np.isin(data['kind'],[0,1,2]).all():shape_errors.append(name)
                times.append(float(data['time_s']));native_counts.append(int((data['kind']==1).sum()))
                finite=np.isfinite(data['ranges_m'])
                if not np.allclose(np.linalg.norm(data['points'][finite],axis=1),data['ranges_m'][finite],atol=2e-6):shape_errors.append(name+':range')
        rows=[json.loads(s) for s in (root/'policy_outputs'/f'episode_{number:03d}_{case["task"]["target"]["name"]}'/'predictions.jsonl').read_text().splitlines()]
        keys=sorted(record['sha256'])
        good=(not wrong and not shape_errors and len(keys)==record['scans']==len(rows)
            and len(keys)==len(list((folder/'lidar').glob('*.npz'))) and np.all(np.diff(times)>0)
            and all(abs(a-b['time_s'])<1e-8 for a,b in zip(times,rows)))
        records.append(dict(id=case['id'],scans=len(keys),sha_mismatches=wrong,invalid_scan_shapes=shape_errors,
            minimum_environment_returns=min(native_counts),maximum_environment_returns=max(native_counts),passed=bool(good)))
    old_records=[]
    preserved=[]
    previous=manifest.get('baseline_evaluation')
    if previous and Path(previous).name not in preserved and Path(previous).name!=root.name:
        preserved.append(Path(previous).name)
    for name in preserved:
        folder=project/'outputs'/name;old_manifest=read_json(folder/'manifest.json');wrong=[]
        for case in old_manifest['cases']:
            episode=folder/'episodes'/case['id']
            for artifact,digest in read_json(episode/'complete.json')['sha256'].items():
                if sha256(episode/artifact)!=digest:wrong.append(case['id']+'/'+artifact)
        html_ok=sha256(folder/'index.html')==read_json(folder/'final_completion.json')['html_sha256']
        old_records.append(dict(evaluation=name,cases=len(old_manifest['cases']),committed_artifact_mismatches=wrong,original_html_preserved=html_ok,passed=not wrong and html_ok))
    ready=read_json(root/'policy_model_ready.json')
    config_source=project/manifest.get('config_source_file','config/method_r16_final.json')
    config_ok=read_json(root/'config.json')==manifest['adapter_config']==read_json(config_source)
    laser_only=manifest['adapter_config'].get('geometry',{}).get('backend')=='laser_icp'
    disabled_depth=(laser_only and ready.get('depth_model') is None
        and ready.get('rgb_depth_estimation_enabled') is False
        and ready.get('rgb_used_for_localization') is False
        and ready.get('pose_source')=='C1_only_local_scan_matching'
        and manifest['adapter_config']['geometry'].get('depth_provider')=='disabled'
        and not manifest['adapter_config'].get('rgb_height_guard',{}).get('enabled'))
    target_only=bool(manifest['adapter_config'].get('target_depth',{}).get('enabled'))
    target_asset=ready.get('target_depth_model') or {}
    target_depth_ok=(target_only and laser_only and ready.get('depth_model') is None
        and ready.get('rgb_depth_estimation_enabled') is True
        and ready.get('rgb_depth_scope')=='SAM_positive_target_only'
        and ready.get('rgb_depth_used_for_occupancy') is False
        and ready.get('rgb_used_for_localization') is False
        and ready.get('pose_source')=='C1_only_local_scan_matching'
        and target_asset.get('weights_sha256')==manifest['adapter_config']['geometry']['depth_weights_sha256']
        and sha256(project/manifest['adapter_config']['geometry']['depth_weights'])==target_asset.get('weights_sha256'))
    assets_ok=((target_depth_ok if target_only else disabled_depth) if laser_only else
        sha256(project/'rgbnav/weights/moge2_b/model.pt')==ready['depth_model']['weights_sha256'])
    result=dict(checked_at_utc=datetime.now(timezone.utc).isoformat(),runtime_sources=len(manifest['evaluation_source_sha256']),changed_runtime_sources=changed,
        cases=records,preserved_evaluations=old_records,configs_match=config_ok,
        depth_weights_verified=None if laser_only else assets_ok,rgb_depth_disabled_verified=bool(disabled_depth),
        rgb_depth_target_only_verified=bool(target_depth_ok),
        policy_input_keys=ready['observation_keys'],no_world_pose_in_policy_contract='world_pose' not in ready['observation_keys'],
        passed=not changed and config_ok and assets_ok and all(r['passed'] for r in records+old_records))
    write_json(root/'artifact_validation.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['cases','preserved_evaluations']}))
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
