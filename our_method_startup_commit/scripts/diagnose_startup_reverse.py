"""Offline startup-direction diagnosis using original C1 maps and ray certificates."""
import argparse
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from r16_tools.replay import restore
from rgbnav.curvature_map import advance
from rgbnav.evaluation import read_json,write_json,sha256,yaw
from rgbnav.motion_lease import leased_motion_safe
from rgbnav.practical_navigator import PracticalNavigator
from rgbnav.startup_egress import StartupEgressChecker
from rgbnav.startup_survey import StartupSurvey
from rgbnav.trajectory_follower import TrajectoryFollower


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--case-id',default='task_000049_a00')
    args=parser.parse_args();root=args.evaluation.resolve();out=args.output.resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Use a new diagnostic output directory')
    out.mkdir(parents=True,exist_ok=True)
    manifest=read_json(root/'manifest.json');config=read_json(root/'config.json')
    case=next(c for c in manifest['cases'] if c['id']==args.case_id)
    number=manifest['cases'].index(case)+1
    diagnostic=(root/'policy_outputs'/f'episode_{number:03d}_{case["task"]["target"]["name"]}').resolve()
    rows=[json.loads(line) for line in (diagnostic/'predictions.jsonl').read_text().splitlines()]
    episode=root/'episodes'/args.case_id
    observations=[json.loads(line) for line in (episode/'observations.jsonl').read_text().splitlines()]
    protected={str(path):sha256(path) for path in [root/'manifest.json',root/'summary.json',
        root/'full_test_analysis.json',episode/'result.json',episode/'trajectory.npz',
        diagnostic/'predictions.jsonl']}
    events=[];previous=None
    for observation in observations:
        p=observation['policy_prediction'];a=p.get('controller_state',{}).get('adaptive_startup',{})
        signature=(p['reason'],a.get('relocations'),a.get('stage'),p.get('failure'))
        if signature!=previous:
            events.append(dict(time_s=observation['time_s'],reason=p['reason'],failure=p.get('failure'),
                command_vw=p.get('command_vw'),stage=a.get('stage'),probes=a.get('observation_probe_steps'),
                full_relocations=a.get('full_relocations'),egress_distance_m=a.get('egress_distance_m'),
                planned_route=a.get('relocation_path')))
        previous=signature
    frames=[];plot_states={}
    for stamp in [0.,1.8,2.5,3.2,3.3,5.3]:
        row=next(r for r in rows if abs(r['time_s']-stamp)<1e-8)
        grid,pose=restore(diagnostic,rows,row,config)
        checker=StartupEgressChecker(grid,[0.,0.]);before=grid.seen.copy(),grid.log_odds.copy()
        previous_velocity=row['controller_state']['safety_previous_velocity_vw']
        leases=[dict(v_m_s=v,w_rad_s=w,passed=bool(leased_motion_safe(checker,pose,previous_velocity,[v,w])))
                for v,w in [(0.,.2),(0.,-.2),(0.,.7),(0.,-.7),(.06,0.),(-.06,0.),(.12,0.),(-.12,0.)]]
        sweeps=[]
        for distance in [.05,.10,.15,.20,.25,.30,.35]:
            forward=checker.motion(pose,[distance,0.],1.)
            reverse=checker.motion(pose,[-distance,0.],1.)
            end=advance(pose,[-distance,0.],1.)
            sweeps.append(dict(distance_m=distance,forward_sweep_passed=bool(forward),
                reverse_sweep_passed=bool(reverse),
                reverse_endpoint_full_rotation_passed=bool(checker.rotation_clear(end[:2])) if reverse else None))
        assert np.array_equal(before[0],grid.seen) and np.array_equal(before[1],grid.log_odds)
        frames.append(dict(time_s=stamp,estimated_pose=pose.tolist(),margin_m=checker.margin,
            probe_steps=row['controller_state']['adaptive_startup']['observation_probe_steps'],
            full_rotation_passed=bool(checker.rotation_clear(pose[:2])),leases=leases,sweeps=sweeps))
        if stamp in (0.,3.3):plot_states[stamp]=(grid,pose)
    row=next(r for r in rows if abs(r['time_s']-3.3)<1e-8)
    grid,pose=restore(diagnostic,rows,row,config)
    nav=PracticalNavigator(config);nav._grid=grid;nav._pose=pose;nav.time_s=3.3
    nav.startup_survey.egress_anchor=np.zeros(2);nav.startup_survey.stage='relocate'
    gated=nav.output([-.06,0.],'offline_reverse_gate_probe',{})
    follower=TrajectoryFollower(config)
    command,follow=follower.command(pose,np.array([pose,advance(pose,[-.1,0.],1.)]),np.zeros(2))
    budget_probes=[]
    for used in [3,2]:
        survey=StartupSurvey(config);survey.egress_anchor=np.zeros(2);survey.stage='brake_for_relocation'
        survey.probe_steps=used;survey.egress_distance=row['controller_state']['adaptive_startup']['egress_distance_m']
        path=survey.relocation_route(grid,pose)
        budget_probes.append(dict(used_probes=used,extra_forward_probe_available=used<3,
                                 original_relocation_route_found=path is not None))
    arrays=np.load(episode/'trajectory.npz',allow_pickle=False);states=arrays['states'];commands=arrays['commands']
    metrics=dict(duration_sim_s=float(states[-1,1]),
        actual_path_length_m=float(np.linalg.norm(np.diff(states[:,2:4],axis=0),axis=1).sum()),
        actual_absolute_yaw_travel_rad=float(np.abs(np.diff(np.unwrap(yaw(states[:,5:9])))).sum()),
        applied_linear_command_min=float(commands[:,6].min()),
        applied_linear_command_max=float(commands[:,6].max()),
        applied_angular_command_max_abs=float(np.abs(commands[:,7]).max()))
    for path,digest in protected.items():assert sha256(path)==digest
    for name,digest in manifest['evaluation_source_sha256'].items():assert sha256(ROOT/name)==digest
    result=dict(case_id=args.case_id,source_evaluation=str(root),mode='offline counterfactual safety queries only',
        new_physical_rollouts=0,world_pose_used_for_candidate_checks=False,source_ray_history_restored=True,
        default_policy_changed=False,original_scores_unchanged=True,
        original_startup_settings=config['startup_egress'],events=events,metrics=metrics,
        frames=frames,original_startup_gate_probe=dict(requested_vw=[-.06,0.],
            emitted_vw=gated['command_vw'],final_gate=gated['controller_state']['final_command_gate']),
        reverse_follower_probe=dict(command_vw=command.tolist(),reason=follow['reason']),
        forward_probe_budget_ablation=budget_probes,input_sha256=protected,
        conclusion='Forward-only startup excludes locally safe reverse recovery after forward probes; '
                   'reverse sweeps do not prove a full-turn site or end-to-end success. Initially reverse is not certified. '
                   'A full-circle-before-survey requirement also suppresses locally safe partial turns after relocation.')
    write_json(out/'diagnosis.json',result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    figure,axes=plt.subplots(1,2,figsize=(12,5.6),layout='constrained')
    footprint=config['robot']['footprint_xy_m']
    def rectangle(axis,q,margin,color,style='-'):
        a,b,c,d=footprint
        corners=np.array([[a-margin,b-margin],[c+margin,b-margin],[c+margin,d+margin],[a-margin,d+margin]])
        cs,sn=np.cos(q[2]),np.sin(q[2]);xy=corners@np.array([[cs,sn],[-sn,cs]])+q[:2]
        axis.add_patch(Polygon(xy,closed=True,fill=False,edgecolor=color,lw=1.6,ls=style))
    for axis,stamp in zip(axes,[0.,3.3]):
        g,q=plot_states[stamp];known,occupied=g.layers();image=np.full((*known.shape,3),.42)
        image[known]=[.94,.95,.96];image[occupied]=[.85,.24,.23]
        lo=g.origin;hi=lo+np.array(known.shape)*g.resolution
        axis.imshow(image.transpose(1,0,2),origin='lower',extent=[lo[0],hi[0],lo[1],hi[1]],interpolation='nearest')
        rectangle(axis,q,0.,'#1559ad');rectangle(axis,q,.075,'#1559ad','--')
        axis.scatter(*q[:2],s=25,c='#1559ad')
        if stamp==0.:
            axis.annotate('',xy=q[:2]+[.15,0.],xytext=q[:2],arrowprops=dict(arrowstyle='->',color='#138344',lw=2.8))
            label='Forward 15 cm: PASS\nReverse 5 cm: BLOCKED\nFull rotation: BLOCKED'
        else:
            end=advance(q,[-.25,0.],1.);rectangle(axis,end,.07375,'#138344','--')
            axis.annotate('',xy=end[:2],xytext=q[:2],arrowprops=dict(arrowstyle='->',color='#138344',lw=2.8))
            axis.annotate('',xy=q[:2]+[.05,0.],xytext=q[:2],arrowprops=dict(arrowstyle='->',color='#b32222',lw=2.8))
            label='Forward 5 cm: BLOCKED\nReverse 5-25 cm: PASS\nFull rotation after reverse: BLOCKED'
        axis.text(.02,.98,label,transform=axis.transAxes,va='top',fontsize=10,
                  bbox=dict(facecolor='white',alpha=.92,edgecolor='none'))
        axis.set(xlim=(-.75,.9),ylim=(-.72,.72),aspect='equal',xlabel='C1 map x (m)',ylabel='C1 map y (m)',title=f'Saved map at t={stamp:.1f} s')
        axis.grid(alpha=.12)
    figure.suptitle('049 startup diagnosis: offline replay with original footprint, margin and source-ray certificates')
    figure.savefig(out/'startup_direction_replay.png',dpi=160)
    snapshot=out/'source_snapshot';snapshot.mkdir()
    shutil.copy2(Path(__file__),snapshot/Path(__file__).name)
    print(json.dumps(dict(output=str(out),frames=len(frames),metrics=metrics,
        startup_reverse_emitted=gated['command_vw'],reverse_follower=follow['reason'])))


if __name__=='__main__':main()
