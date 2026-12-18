"""Verify v2 native wiring without promoting shadow motion to v2 certification."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'depth_method'),str(ROOT/'our_method')]
from rgbd_v2.validation import protected_assets
from rgbd_v2 import REVISION


def read(path):return json.loads(path.read_text())


def audit(folder):
    experiment=read(folder/'experiment.json');completion=read(folder/'completion_receipt.json')
    frozen=read(folder/'frozen_source_sha256.json');errors=[];cases=[]
    for name in experiment['cases']:
        case=folder/'native'/name;rows=[json.loads(l) for l in (case/'decisions.jsonl').read_text().splitlines()]
        mode=experiment['v2_backend_mode'];shadow=mode in ('off','shadow')
        for index,row in enumerate(rows):
            meta=row.get('depth_v2',{})
            if meta.get('implementation_revision')!=REVISION or meta.get('backend_mode')!=mode:
                errors.append([name,index,'wrong_v2_backend'])
            if meta.get('strict_native_navigation_accepted') is not False:
                errors.append([name,index,'unjustified_navigation_acceptance'])
            if row['implementation_revision']!=REVISION:errors.append([name,index,'wrong_top_revision'])
            if row['observation_sequence']!=index:errors.append([name,index,'source_sequence'])
            v,w=row['command_vw'];stage=row['stage']
            if v<0 or v>(0 if stage==1 else .03 if stage==3 else .12)+1e-9:
                errors.append([name,index,'linear_limit'])
            if abs(w)>(.6 if stage==1 else .2 if stage==3 else .4)+1e-9:
                errors.append([name,index,'angular_limit'])
        sources=read(case/'source_sha256.json')
        for path,value in sources.items():
            if frozen.get(path)!=value or hashlib.sha256((case/'source_snapshot'/path).read_bytes()).hexdigest()!=value:
                errors.append([name,path,'source_not_frozen'])
        saved_layers=False
        for path in sorted((case/'maps').glob('*.npz'))[-1:]:
            with np.load(path,allow_pickle=False) as data:
                saved_layers=('depth_v2_stats_json' in data.files and
                              all(f'body_{i}_{state}' in data.files
                                  for i in range(2) for state in ('occupied','free','pending')))
        if not saved_layers:errors.append([name,'v2_layers_not_saved'])
        result=read(case/'result.json');last=rows[-1]
        cases.append(dict(case=name,frames=len(rows),outcome=result['outcome'],collisions=len(result['contacts']),
            backend_mode=mode,motion_authority='legacy_registered_protocol' if shadow else 'v2_strict_continuous_geometry',
            shadow_query_count=last['depth_v2']['shadow_queries'],
            strict_vs_legacy_query_disagreements=last['depth_v2']['shadow_disagreements'],
            full_padded_height_covered=last['depth_v2']['full_geometry_audit']['full_padded_volume_covered'],
            stage2_nonzero=sum(r['stage']==2 and any(r['command_vw']) for r in rows),
            v2_layers_saved=saved_layers,
            full_v2_navigation_case=not shadow))
    assets=protected_assets()
    if not completion.get('all_safety_replays_passed'):errors.append('canonical_lease_replay_failed')
    if not completion.get('actual_sources_match_frozen'):errors.append('canonical_source_check_failed')
    if not assets['passed']:errors.append('protected_assets_changed')
    return dict(scope='v2_native_integration_and_source_audit',passed=not errors,errors=errors,cases=cases,
        full_v2_native_cases=sum(c['full_v2_navigation_case'] for c in cases),
        shadow_native_cases=sum(not c['full_v2_navigation_case'] for c in cases),
        canonical_replay_scope='legacy_registered_protocol_only_for_shadow_cases',
        short_smoke_scores_are_navigation_acceptance=False,protected_assets=assets,
        native_duration_limit_s=experiment['native_seconds_limit'],navigation_accepted=False,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--round',type=Path,required=True)
    args=parser.parse_args();folder=args.round.resolve();result=audit(folder)
    (folder/'v2_runtime_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False),flush=True)
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
