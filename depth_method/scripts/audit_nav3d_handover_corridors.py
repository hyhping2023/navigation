"""Causal first-handover view search; design-only settings, no native motion."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--round',type=Path,required=True)
    parser.add_argument('--case',type=Path,required=True)
    parser.add_argument('--label',default='initial_long_view_design_audit')
    args = parser.parse_args()
    run,case = args.round.resolve(),args.case.resolve()
    sys.path[:0] = [str(run/'frozen_source/depth_method'),str(run/'frozen_source/our_method')]
    from femto_dev.navigation import NativeAdapter,NativeFrame
    from femto_dev.stage2_nav3d import Nav3DPolicy
    from femto_dev.stage2_evidence import PersistentEvidenceMap
    from femto_dev.stage2_body import LayeredBodyChecker
    from femto_dev.stage2_slam import compose,inverse,relative
    from rgbnav.motion_lease import leased_motion_safe
    config = json.loads((case/'derived_config.json').read_text())
    settings = json.loads((run/'frozen_source/depth_method/config/femto_stage2_nav3d_v4.json').read_text())
    settings['views'].update(preturn_angles_rad=[.4,-.4,.8,-.8,1.2,-1.2,np.pi/2,-np.pi/2],
                             lookahead_s=4.,preemptive_distance_m=0.,one_view_budget_s=24.,soft_search_budget_s=8.)
    config['development']['stage2_navigation'] = settings
    class Graph:
        correction_revision = 0
        anchor_id = 0
        def update(self,d):
            self.correction_revision = d['correction_revision']
            self.map_from_odom = np.asarray(d['map_from_odom'])
            self.maps = np.asarray(d['keyframe_map_poses']).reshape(-1,3)
            self.odoms = np.asarray(d['keyframe_odom_poses']).reshape(-1,3)
            self.anchor_id = max(0,len(self.maps)-1)
        def source_pose(self,anchor,pose):
            return compose(inverse(self.map_from_odom),compose(self.maps[anchor],relative(self.odoms[anchor],pose)))
    graph = Graph()
    grid = PersistentEvidenceMap(config,graph)
    checker = LayeredBodyChecker(grid)
    adapter = NativeAdapter(config)
    decisions = [json.loads(line) for line in (case/'decisions.jsonl').read_text().splitlines()]
    handover = next(i for i,d in enumerate(decisions) if d['stage']==2)
    for index,d in enumerate(decisions[:handover+1]):
        graph.update(d['slam'])
        stamp = d['observation_time_s']
        pose = np.asarray(d['estimated_pose_se2'])
        frame = NativeFrame(np.asarray(Image.open(case/'rgb'/f'{index:06d}.png').convert('RGB')),
                            np.load(case/'depth_f32'/f'{index:06d}.npy'),stamp,stamp,stamp,index)
        grid.integrate(adapter.aligned_depth_grid(frame),pose)
        checker.anchor = None if d['prior_anchor_se2'] is None else np.asarray(d['prior_anchor_se2'])
    from rgbdnav.planning import advance,wrap
    import math
    directions=[]
    for turn in [0.,.55,-.55,1.1,-1.1,np.pi/2,-np.pi/2,2.2,-2.2,np.pi]:
        yaw=wrap(pose[2]+turn)
        turn_command=[0.,math.copysign(.25,turn)]
        turn_safe=(not turn) or checker.motion(pose,turn_command,abs(turn)/.25)
        turned=pose.copy();turned[2]=yaw
        extent=0.;rejected=None
        if turn_safe:
            for distance in np.arange(.05,.951,.05):
                valid,report=checker.motion(turned,[.12,0.],distance/.12,details=True)
                if not valid:
                    rejected=checker.diagnostic(report);break
                extent=float(distance)
        directions.append(dict(turn_rad=turn,turn_safe=bool(turn_safe),certified_forward_distance_m=extent,blocker=rejected))
    result=dict(scope='causal_handover_all_heading_certified_corridor_diagnostic_not_native',source_sequence=handover,
        future_frames_or_GT_inputs=False,native_executions=0,directions=directions)
    (run/(args.label+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    print([(r['turn_rad'],r['turn_safe'],r['certified_forward_distance_m']) for r in directions],flush=True)

if __name__=='__main__':main()
