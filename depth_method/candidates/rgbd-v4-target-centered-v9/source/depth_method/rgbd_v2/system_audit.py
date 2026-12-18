"""Offline reconstruction of requested nonzero commands and original brakes."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from femto_dev.navigation import NativeAdapter,NativeFrame
from femto_dev.stage2_slam import compose,inverse,relative
from .evidence_map import DepthV2EvidenceMap
from .legacy_adapter import DepthV2Checker


class RecordedGraph:
    correction_revision=0;anchor_id=0
    def update(self,data):
        self.correction_revision=data['correction_revision']
        self.maps=np.asarray(data['keyframe_map_poses']);self.odoms=np.asarray(data['keyframe_odom_poses'])
        self.map_from_odom=np.asarray(data['map_from_odom']);self.anchor_id=max(0,len(self.maps)-1)
    def source_pose(self,anchor,pose):
        return compose(inverse(self.map_from_odom),compose(self.maps[anchor],relative(self.odoms[anchor],pose)))


def replay_nonzero_commands(folder,decisions):
    folder=Path(folder);requested=[r for r in decisions if any(r['command_vw'])]
    if not requested:
        return dict(passed=True,nonzero_requests_checked=0,accepted_nonzero_checked=0,failures=[],
                    scope='empty_nonzero_replay_not_motion_or_navigation_acceptance')
    config=json.loads((folder/'derived_config.json').read_text())
    settings=config['development']['stage2_navigation']['depth_v2']
    settings['traversability']['soft_query_budget_s']=30.
    graph=RecordedGraph();grid=DepthV2EvidenceMap(config,graph);adapter=NativeAdapter(config)
    checker=DepthV2Checker(grid,settings);checked=0;accepted=0;failures=[]
    for row in decisions:
        graph.update(row['slam'])
        if not row['tracking']['tracked']:continue
        seq=row['observation_sequence'];stamp=row['observation_time_s'];pose=np.asarray(row['estimated_pose_se2'])
        raw=NativeFrame(np.asarray(Image.open(folder/'rgb'/f'{seq:06d}.png').convert('RGB')),
                        np.load(folder/'depth_f32'/f'{seq:06d}.npy'),stamp,stamp,stamp,int(seq))
        grid.integrate(adapter.aligned_depth_grid(raw),pose)
        if not np.isclose(grid.pose_budget,row['map']['pose_budget_m'],atol=1e-8):
            raise AssertionError('Causal source-budget replay differs')
        checker.anchor=None if row['prior_anchor_se2'] is None else np.asarray(row['prior_anchor_se2'])
        if any(row['command_vw']):
            checked+=1;accepted+=int(row.get('system_receiver_accepted',False))
            valid=checker.certify_native_lease(pose,row['receiver_applied_vw'],row['command_vw'])
            if not valid:failures.append(dict(source_sequence=seq,diagnostic=checker.diagnostic()))
    return dict(passed=not failures,nonzero_requests_checked=checked,accepted_nonzero_checked=accepted,
                failures=failures,scope='causal_complete_body_and_all_native_early_brakes',
                no_future_sources=True,GT_policy_input=False)
