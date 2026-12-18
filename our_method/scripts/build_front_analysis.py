"""Append embedded front-axis diagnostics; distinguish estimates from truth."""
import argparse
import base64
import json
import math
from pathlib import Path
import numpy as np
from rgbnav.evaluation import read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    args = parser.parse_args(); root = args.evaluation
    manifest = read_json(root/'manifest.json'); settings = manifest['adapter_config']['front_alignment']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    records = []; sections = []
    for number, case in enumerate(manifest['cases'], 1):
        key = case['id']; category = case['task']['target']['name']
        folder = root/'episodes'/key
        if not (folder/'complete.json').exists(): continue
        path = root/'policy_outputs'/f'episode_{number:03d}_{category}'/'predictions.jsonl'
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        points = [r for r in rows if r.get('controller_state', {}).get('front_errors')]
        trajectory = np.load(folder/'trajectory.npz')['states']
        target = case['task']['target']; angle = target['goal_yaw']
        delta = trajectory[-1, 2:4]-target['goal_xy']
        forward = np.array([math.cos(angle), math.sin(angle)])
        lateral = np.array([-forward[1], forward[0]])
        last = rows[-1]
        result = read_json(folder/'result.json')
        record = dict(id=key, category=category,
            outcome=result['outcome'],physical_reference_position_error_m=result['position_error_m'],
            physical_reference_heading_error_rad=result['heading_error_rad'],
            estimated_front_frames=len(points), estimated_front_ready_frames=sum(bool(r['controller_state'].get('front_pose_ready')) for r in points),
            final_online_front_pose=last.get('target_state', {}).get('front_pose'),
            final_online_front_errors=last.get('controller_state', {}).get('front_errors'),
            physical_reference_lateral_m=float(lateral@delta), physical_reference_forward_m=float(forward@delta),
            physical_reference_axis_definition='Reference goal heading, not measured object facade normal',
            first_terminal=next((dict(time_s=r['time_s'], reason=r['reason'], front_errors=r['controller_state'].get('front_errors')) for r in rows if r.get('terminal')), None))
        online_front=last.get('target_state',{}).get('front_pose')
        if online_front is not None:
            # Align only for posthoc analysis at the same timestamp. Neither
            # this reference point nor measured pose is sent to the policy.
            from rgbnav.object_front import front_errors
            physical=trajectory[np.abs(trajectory[:,1]-last['time_s']).argmin()]
            w,x,y,z=physical[5:9]
            truth_yaw=math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
            state=last['controller_state'];alpha=state['pose_yaw']-truth_yaw
            rotation=np.array([[math.cos(alpha),-math.sin(alpha)],[math.sin(alpha),math.cos(alpha)]])
            reference_xy=np.asarray(state['pose_xy'])+rotation@(np.asarray(target['goal_xy'])-physical[2:4])
            front={k:np.asarray(v) if k in ('center_xy','normal_xy') else v for k,v in online_front.items()}
            record['reference_goal_in_current_estimated_front_coordinates']=front_errors(front,
                [*reference_xy,target['goal_yaw']+alpha],settings['preferred_standoff_m'])
            record['reference_alignment_scope']='Truth pose used only to transform the reference goal into the current estimated map for diagnosis. This is not measured object-front geometry and never enters control.'
        record['final_planner']=last.get('controller_state',{}).get('planner_info')
        fronts=[(r['time_s'],r.get('target_state',{}).get('front_pose')) for r in rows]
        fronts=[(t,f) for t,f in fronts if f is not None]
        jumps=[float(np.linalg.norm(np.asarray(b['center_xy'])-a['center_xy'])) for (_,a),(_,b) in zip(fronts,fronts[1:])]
        recent=[f for t,f in fronts if t>=last['time_s']-10.]
        record['front_center_max_step_m']=max(jumps,default=0.)
        record['recent_horizontal_clipping_fraction']=sum(not f['center_complete'] for f in recent)/len(recent) if recent else None
        if record['first_terminal'] is not None:
            record['diagnosis']=('在线正面站位判据触发，原参考终点评分通过。' if result['outcome']=='success' else '在线正面站位判据触发；原参考终点评分仍未通过。')+'在线估计误差与真实参考终点误差分别列出。'
        elif result['outcome']=='navigation_stalled':
            if manifest['adapter_config'].get('hierarchical',{}).get('enabled'):
                stops=[r['time_s'] for r in rows if r['reason']=='brake_at_near_target_position']
                requested=[r['time_s'] for r in rows if r['reason']=='request_fresh_station_detection']
                checks={t:n for r in rows for t,n in zip(r['controller_state'].get('station_detection_times_s',[]),r['controller_state'].get('station_detection_counts',[]))}
                record.update(first_near_station_stop_s=stops[0] if stops else None,
                    first_facing_confirmation_request_s=requested[0] if requested else None,
                    station_current_detection_checks=len(checks),accepted_station_current_detections=sum(n>0 for n in checks.values()))
                record['diagnosis']=('已到达近距规划站位并执行转向，但当前图像中的目标复检未被接受，ARRIVE 保持关闭，最终停滞。' if stops and checks and not any(checks.values())
                    else '近距 SE(2) 路线与执行匹配仍未完成，最终停滞；未声明到达。')
            elif recent and record['recent_horizontal_clipping_fraction']>.5:
                record['diagnosis']='未触发到达。近处观测多次水平裁剪，正面中心估计出现波动，联合到达条件未持续成立；最终触发平移停滞。'
            else:
                record['diagnosis']='未触发到达。最后规划只得到部分路线，未选出可预留目标转向空间的观察站位；原地补充观测后触发平移停滞。'
        else:
            record['diagnosis']='按本次实际物理结果记录，未将在线估计当作真实物体位姿。'
        ablation=root/'fridge_planning_ablation.json'
        if category=='fridge' and ablation.exists():
            record['offline_planning_ablation']=read_json(ablation)
        paired=root/'paired_comparison.json'
        if paired.exists():record['paired_comparison']=read_json(paired)
        records.append(record)
        fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
        times = [r['time_s'] for r in points]
        for ax, name, label, center, tolerance in zip(axes,
                ['lateral_m', 'standoff_m', 'heading_error_rad'],
                ['Estimated lateral (m)', 'Estimated front standoff (m)', 'Estimated normal heading error (rad)'],
                [0., settings['preferred_standoff_m'], 0.],
                [settings['lateral_tolerance_m'], settings['distance_tolerance_m'], settings['heading_tolerance_rad']]):
            ax.axhspan(center-tolerance, center+tolerance, alpha=.15, color='green')
            ax.plot(times, [r['controller_state']['front_errors'][name] for r in points])
            valid = [r for r in points if r['controller_state'].get('front_pose_ready')]
            ax.scatter([r['time_s'] for r in valid], [r['controller_state']['front_errors'][name] for r in valid], s=5, color='green')
            ax.set_ylabel(label); ax.grid(alpha=.2)
        axes[-1].set_xlabel('simulation seconds'); axes[0].set_title(key+' / RGB-estimated object coordinates')
        fig.tight_layout(); output = root/'plots'/f'{key}_front_alignment.png'; fig.savefig(output, dpi=115); plt.close(fig)
        encoded = base64.b64encode(output.read_bytes()).decode()
        comparison=[]
        for label, directory in [('v5.3 真实末帧',root.parent/'validation_v5_target_turn_fixed'/'episodes'/key/'rgb'),
                (manifest['adapter_config']['method_revision']+' 真实末帧',folder/'rgb')]:
            frames=sorted(directory.glob('*.png'))
            if frames:
                data=base64.b64encode(frames[-1].read_bytes()).decode()
                comparison.append(f'<div><p>{label}</p><img alt="{label}" src="data:image/png;base64,{data}"></div>')
        pair='<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:16px">'+''.join(comparison)+'</div>'
        sections.append(f'<section><h2>{category}：正面站位诊断</h2>'+pair+f'<p>{record["diagnosis"]}</p><p>绿色点表示历史多视角几何与当前表面确认通过，色带为在线到达阈值。曲线来自RGB估计，不是真实物体位姿误差。按原参考站位朝向分解，真实末端横向偏差 {record["physical_reference_lateral_m"]:.3f}m、纵向偏差 {record["physical_reference_forward_m"]:.3f}m。</p><img alt="RGB estimated front axis errors" src="data:image/png;base64,{encoded}"><pre>{json.dumps(record, ensure_ascii=False, indent=2)}</pre></section>')
    write_json(root/'front_alignment_analysis.json', dict(kind='online_estimates_plus_posthoc_reference_frame_errors',
        physical_object_front_ground_truth_available=False, oracle_used_for_control=False, records=records))
    index = root/'index.html'; page = index.read_text()
    marker = '<!-- front_alignment_analysis -->'
    if marker in page: page = page.split(marker)[0]
    else: page = page.rsplit('</html>', 1)[0]
    index.write_text(page+marker+''.join(sections)+'</html>')
    print(json.dumps(dict(front_analysis_cases=len(records), embedded_html_bytes=index.stat().st_size)))


if __name__ == '__main__':
    main()
