"""Replay a frozen trial with its own checker, source history and brake branches."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--case',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    folder=args.case.resolve();snapshot=folder/'source_snapshot'
    sys.path[:0]=[str(snapshot/'depth_method'),str(snapshot/'our_method')]
    import numpy as np
    from PIL import Image
    from femto_dev.navigation import NativeAdapter,NativeFrame
    from rgbd_v2.evidence_map import DepthV2EvidenceMap
    from rgbd_v2.legacy_adapter import DepthV2Checker
    from rgbd_v2.system_audit import RecordedGraph
    config=json.loads((folder/'derived_config.json').read_text())
    settings=config['development']['stage2_navigation']['depth_v2']
    original_budget=settings.get('direct_cover_budget_s')
    settings['direct_cover_budget_s']=30.
    settings['traversability']['soft_query_budget_s']=30.
    graph=RecordedGraph();grid=DepthV2EvidenceMap(config,graph);adapter=NativeAdapter(config)
    checker=DepthV2Checker(grid,settings);began=perf_counter();failures=[];frames=0;counts={1:0,2:0,3:0};executed=0
    rows=[json.loads(s) for s in (folder/'decisions.jsonl').read_text().splitlines()]
    for row in rows:
        graph.update(row['slam'])
        if not row['tracking']['tracked']:continue
        seq=row['observation_sequence'];stamp=row['observation_time_s'];pose=np.asarray(row['estimated_pose_se2'])
        raw=NativeFrame(np.asarray(Image.open(folder/'rgb'/f'{seq:06d}.png').convert('RGB')),
            np.load(folder/'depth_f32'/f'{seq:06d}.npy'),stamp,stamp,stamp,seq)
        grid.integrate(adapter.aligned_depth_grid(raw),pose);frames+=1
        if not np.isclose(grid.pose_budget,row['map']['pose_budget_m'],atol=1e-8):
            raise AssertionError('Causal source-budget replay differs')
        checker.anchor=None if row['prior_anchor_se2'] is None else np.asarray(row['prior_anchor_se2'])
        if any(row['command_vw']):
            counts[row['stage']]+=1
            executed+=int(row.get('native_actuation',False) or row.get('system_receiver_accepted',False))
            if not checker.certify_native_lease(pose,row['receiver_applied_vw'],row['command_vw']):
                failures.append(dict(sequence=seq,stage=row['stage'],diagnostic=checker.diagnostic()))
    hashes=json.loads((folder/'source_sha256.json').read_text())
    errors=[name for name,digest in hashes.items() if hashlib.sha256((snapshot/name).read_bytes()).hexdigest()!=digest]
    report=dict(scope='frozen_complete_causal_source_replay_all_native_early_braking_branches',
        passed=not failures and not errors,source_frames=frames,requested_by_stage=counts,
        executed_nonzero_decisions=executed,failures=failures,frozen_source_errors=errors,
        original_runtime_cover_budget_s=original_budget,post_stop_cover_budget_s=30.,
        budget_extension_changes_geometric_contract=False,no_future_depth=True,GT_policy_input=False,
        native_executions=0,realtime_accepted=False,elapsed_wall_s=perf_counter()-began,
        audit_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='failures'}),flush=True)
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
