"""Object-centered, standalone visual report for paired stage-3 branches."""
import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
from rgbnav.stage3_comparison_runtime import write

ROOT=Path(__file__).resolve().parents[1]
MODES=['original','servo','servo_mpc']
LABELS={'original':'原第三阶段','servo':'改进伺服','servo_mpc':'伺服＋MPC'}
HEADINGS={'sink':0.,'microwave':np.pi,'stove':np.pi/2,'toaster':np.pi/2}
NAMES={'sink':'水槽','microwave':'微波炉','stove':'灶台','toaster':'烤面包机'}


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def encode(ep):
    out=ep/'front_rgb.mp4'
    if not out.exists():
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-y','-framerate','10',
            '-i',str(ep/'rgb/frame_%06d.png'),'-an','-c:v','libx264','-threads','2',
            '-preset','fast','-crf','24','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],check=True)
    return out


def quantiles(values):
    return dict(p50_ms=float(np.quantile(values,.5)*1000),p95_ms=float(np.quantile(values,.95)*1000),
                maximum_ms=float(max(values)*1000)) if values else None


def metrics(ep,target):
    result=json.loads((ep/'result.json').read_text());states=np.load(ep/'trajectory.npz')['states']
    obs=[json.loads(x) for x in (ep/'observations.jsonl').read_text().splitlines()]
    center=np.array(target['center_m'][:2]);heading=HEADINGS[target['name']]
    tangent=np.array([-np.sin(heading),np.cos(heading)])
    xy=states[-1,2:4];q=states[-1,5:9]
    yaw=np.arctan2(2*(q[0]*q[3]+q[1]*q[2]),1-2*(q[2]**2+q[3]**2))
    lateral=abs(float((xy-center)@tangent));angle=abs(float(np.arctan2(np.sin(yaw-heading),np.cos(yaw-heading))))
    active=[o['policy_prediction'] for o in obs if not o.get('shared_entry_packet')
            and (result['decision_stop_time_s'] is None or o['time_s']<=result['decision_stop_time_s'])]
    latencies=[p['latency_wall_s'] for p in active]
    controller=[p.get('stage3_control',{}) for p in active]
    solves=[p['solver'] for p in controller if 'solve_and_check_wall_s' in p.get('solver',{})]
    refs=[p['reference'] for p in controller if p.get('reference')]
    reference=refs[0] if refs else None
    commands=np.array([o['policy_prediction']['command_vw'] for o in obs])
    signs=[]
    for v in commands[:,0]:
        s=int(np.sign(v)) if abs(v)>.01 else 0
        if s and (not signs or signs[-1]!=s):signs.append(s)
    path=float(np.linalg.norm(np.diff(states[:,2:4],axis=0),axis=1).sum())
    # Use the established sustained-command convention (>= 0.2 s, |v|>0.01).
    runs=[]
    for o in obs:
        v=o['policy_prediction']['command_vw'][0];s=int(np.sign(v)) if abs(v)>.01 else 0
        if not runs or runs[-1][0]!=s:runs.append([s,o['time_s'],o['time_s']+.1])
        else:runs[-1][2]=o['time_s']+.1
    sustained=[]
    for s,a,b in runs:
        if s and b-a>=.2-1e-8 and (not sustained or sustained[-1]!=s):sustained.append(s)
    samples=[]
    for o in obs:
        j=int(abs(states[:,1]-o['time_s']).argmin());p=states[j];qc=p[5:9]
        a=np.arctan2(2*(qc[0]*qc[3]+qc[1]*qc[2]),1-2*(qc[2]**2+qc[3]**2))
        samples.append(dict(t=o['time_s'],x=float(p[2]),y=float(p[3]),yaw=float(a),
            reason=o['policy_prediction']['reason'],terminal=bool(o['policy_prediction'].get('terminal'))))
    return dict(**result,centerline_cm=lateral*100,facade_heading_deg=angle*180/np.pi,
                object_center_distance_cm=float(np.linalg.norm(xy-center)*100),
                path_cm=path*100,reversals=max(0,len(sustained)-1),latency=quantiles(latencies),
                controller_latency=quantiles([p['controller_wall_s'] for p in controller if 'controller_wall_s' in p]),
                solver_latency=quantiles([p['solve_and_check_wall_s'] for p in solves]),
                mpc_updates=len(solves),mpc_used=sum(p['used'] for p in solves),
                mpc_deadlines=sum(p['deadline'] for p in solves),reference=reference,
                fallback_original=any(p.get('fallback')=='original_stage3_no_checked_route' for p in controller),
                samples=samples)


def build(folder,dest):
    dest.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((folder/'manifest.json').read_text());records=[];sources=[];encode_paths=[]
    for i,case in enumerate(manifest['cases']):
        summary=json.loads((folder/f'eval_{i}/result.json').read_text())
        row=dict(id=case['id'],target=case['task']['target'],stage3_reached=summary['stage3_reached'],trials={})
        if summary['stage3_reached']:
            starts=[]
            for mode in MODES:
                ep=folder/f'eval_{i}'/mode;row['trials'][mode]=metrics(ep,row['target']);encode_paths.append(ep)
                starts.append(np.load(ep/'trajectory.npz')['states'][0,2:19])
                sources.extend(dict(path=str((ep/n).relative_to(ROOT.parent)),sha256=sha(ep/n))
                               for n in ['result.json','trajectory.npz','observations.jsonl'])
            baseline=row['trials']['original']
            for trial in row['trials'].values():
                trial['task_success']=bool(trial['terminal'] and trial['safe'] and trial['settled'] and trial['target_visible']
                    and trial['centerline_cm']<=3. and trial['facade_heading_deg']<=.05*180/np.pi
                    and trial['object_center_distance_cm']<=baseline['object_center_distance_cm']+1.)
            row['maximum_physical_fork_difference']=float(max(np.max(abs(s-starts[0])) for s in starts))
            a=row['trials']['servo']['reference'];b=row['trials']['servo_mpc']['reference']
            row['new_modes_same_reference']=bool((a is None and b is None) or
                (a is not None and b is not None and a.get('reference_path')==b.get('reference_path')
                 and a.get('goal_map_pose')==b.get('goal_map_pose') and a.get('passed')==b.get('passed')))
            assert row['new_modes_same_reference']
        else:row['approach_failure']=summary['approach']
        records.append(row)
    with ThreadPoolExecutor(max_workers=3) as pool:
        videos=list(pool.map(encode,encode_paths))
    data=dict(protocol=manifest['stage3_protocol'],cases=records,evidence=sources,
              original_R16_sources_unchanged=json.loads((folder/'original_R16_validation.json').read_text())['unchanged'])
    summary={}
    for mode in MODES:
        trials=[r['trials'][mode] for r in records if mode in r['trials']]
        summary[mode]=dict(executions=len(trials),task_success=sum(t['task_success'] for t in trials),
            collisions=sum(not t['safe'] for t in trials),terminal=sum(t['terminal'] for t in trials),
            mean_centerline_cm=float(np.mean([t['centerline_cm'] for t in trials])) if trials else None,
            mean_facade_heading_deg=float(np.mean([t['facade_heading_deg'] for t in trials])) if trials else None,
            mean_object_distance_cm=float(np.mean([t['object_center_distance_cm'] for t in trials])) if trials else None,
            mean_stage3_decision_s=float(np.mean([t['decision_stop_time_s'] for t in trials if t['decision_stop_time_s'] is not None])) if trials else None,
            original_fallbacks=sum(t['fallback_original'] for t in trials),
            mpc_updates=sum(t['mpc_updates'] for t in trials),mpc_used=sum(t['mpc_used'] for t in trials),
            mpc_deadlines=sum(t['mpc_deadlines'] for t in trials))
    data['summary']=summary;write(dest/'comparison_data.json',data);write(folder/'analysis.json',data)
    media={}
    for i,case in enumerate(manifest['cases']):
        if not records[i]['stage3_reached']:continue
        media[case['id']]={mode:'data:video/mp4;base64,'+base64.b64encode((folder/f'eval_{i}'/mode/'front_rgb.mp4').read_bytes()).decode() for mode in MODES}
    payload=json.dumps(dict(data=data,media=media),ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
    template=(Path(__file__).parent/'stage3_comparison_template.html').read_text()
    report=dest/'Stage3_Controller_Comparison.html';report.write_text(template.replace('__PAYLOAD__',payload))
    write(dest/'artifact_manifest.json',dict(files=[dict(path=p.name,bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(dest.iterdir()) if p.is_file()]))
    print(json.dumps(dict(report=str(report),summary=summary),ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True);p.add_argument('--destination',type=Path,required=True)
    args=p.parse_args();build(args.folder.resolve(),args.destination.resolve())
