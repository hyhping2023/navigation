"""Compare stable-axis docking with the previous same-initialization replay."""
import argparse
import base64
from collections import Counter
import html
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from rgbnav.evaluation import read_json, write_json, summarize


def planning(rows):
    changes = [r for i, r in enumerate(rows) if r['controller_state']['plan_id']
        and (not i or r['controller_state']['plan_id'] != rows[i-1]['controller_state']['plan_id'])]
    return dict(visible_plans=len(changes), modes=dict(Counter(r['controller_state']['phase'] for r in changes)),
        no_new_detection_at_plan=sum(not r['detection_ran'] for r in changes),
        safety_brake_frames=sum(r['reason']=='live_laser_safety_brake' for r in rows),
        first_axis_s=next((r['controller_state']['axis_first_seen_s'] for r in rows
            if r['controller_state'].get('axis_first_seen_s') is not None), None),
        axis_revisions=max(r['controller_state'].get('axis_revisions', 0) for r in rows),
        axis_multiview_upgrades=max(r['controller_state'].get('axis_multiview_upgrades', 0) for r in rows),
        goal_region_captured_at_s=next((r['time_s'] for r in rows if r['controller_state'].get('semantic_goal_region_captured')), None),
        single_forward_creep_frames=sum(r['reason']=='single_forward_laser_checked_creep' for r in rows),
        single_forward_creep_done=rows[-1]['controller_state'].get('single_forward_creep_done', False),
        live_angular_alignment_frames=sum(r['reason']=='live_laser_guarded_partial_alignment' for r in rows),
        station_selections=max(r['controller_state'].get('docking_station_selections', 0) for r in rows),
        selected_standoff_m=rows[-1]['controller_state'].get('selected_standoff_m'),
        causal_tracking_frames=sum(r.get('tracked_target_mask_count',0)>0 for r in rows),
        last_visual_association=rows[-1]['target_state'].get('visual_association'),
        policy_terminal=bool(rows[-1]['terminal']), final_reason=rows[-1]['reason'],
        target_known_exploration_frames=sum(r['target_state']['confirmed'] and
            r['controller_state'].get('active_semantic_search', False) for r in rows),
        first_pursuit_s=next((r['time_s'] for r in rows
            if r['controller_state'].get('target_directed_pursuit')),None),
        pursuit_exploration_frames=sum(r['controller_state'].get('target_directed_pursuit',False)
            and r['controller_state'].get('active_semantic_search',False) for r in rows),
        pursuit_without_metric_confirmation_frames=sum(r['controller_state'].get('target_directed_pursuit',False)
            and not r['target_state']['confirmed'] for r in rows),
        target_reobservation_transits=max(r['controller_state'].get('target_reobservation_transits',0) for r in rows),
        first_support_boundary_s=next((r['time_s'] for r in rows
            if r['controller_state'].get('support_boundary_selected')),None),
        first_raw_plane_planning_s=next((r['time_s'] for r in rows
            if (r['controller_state'].get('support_boundary_front') or {}).get('raw_C1_plane_refined')),None),
        first_metric_facade_s=next((r['time_s'] for r in rows if r['controller_state'].get('metric_facade_installed')),None),
        first_metric_center_s=next((r['time_s'] for r in rows if (r['target_state'].get('metric_front') or {}).get('geometry_ready')),None),
        paired_complete_routes=max(r['controller_state'].get('paired_complete_routes',0) for r in rows),
        frontal_confirmation_frames=sum(r['controller_state'].get('metric_frontal_confirmation_active',False) for r in rows),
        frontal_confirmation_result=rows[-1]['controller_state'].get('metric_frontal_confirmation_result'),
        emergency_recovery_entries=max(r['controller_state'].get('emergency_recovery_entries',0) for r in rows),
        bounded_full_extent_frames=sum((r['target_state'].get('visual_tracking_metrics') or {}).get('tracking_association_rule')
            =='bounded_full_mask_covers_classified_seed' for r in rows))


def support_diagram(root,number,category,rows,plots,case_id):
    available=[r for r in rows if r['controller_state'].get('support_boundary_front')]
    if not available:return ''
    sample=next((r for r in available if r['controller_state'].get('semantic_goal_region_captured')),available[-1])
    state=sample['controller_state'];front=state['support_boundary_front']
    folder=root/'policy_outputs'/f'episode_{number:03d}_{category}'
    with np.load(folder/f"frame_{sample['frame']:06d}.npz") as z:
        known=z['known'];occupied=z['occupied'];origin=z['origin'];resolution=float(z['resolution'])
        pixels=np.full(known.shape,.5);pixels[known&~occupied]=1.;pixels[occupied]=0.
        pose=z['map_from_base'][:2,3];path=z['path_xy']
    center=np.asarray(front['center_xy']);normal=np.asarray(front['normal_xy']);tangent=np.array([-normal[1],normal[0]])
    target=np.asarray(front['object_center_xy']);distance=state.get('selected_standoff_m')
    station=center+(float(distance) if distance is not None else .5)*normal
    fig,ax=plt.subplots(figsize=(7.,5.))
    ax.imshow(pixels.T,origin='lower',cmap='gray',vmin=0.,vmax=1.,
        extent=[origin[0],origin[0]+known.shape[0]*resolution,origin[1],origin[1]+known.shape[1]*resolution])
    edge=center+np.array([-.6,.6])[:,None]*tangent
    axis=center+np.array([-.5,1.])[:,None]*normal
    ax.plot(edge[:,0],edge[:,1],color='#d38925',lw=2,label='Current C1 support' if front.get('raw_C1_plane_refined') else 'Raster support hypothesis')
    ax.plot(axis[:,0],axis[:,1],'--',color='#c84545',label='Docking middle axis')
    ax.scatter(*target,color='#c84545',marker='*',s=100,label='Estimated semantic target')
    ax.scatter(*center,color='#d38925',marker='x',s=65,label='Axis / support intersection')
    ax.scatter(*station,color='#17846c',marker='s',s=40,label='Axial standoff (planning)')
    ax.scatter(*pose,color='#2459a3',s=35,label='Estimated robot pose')
    if len(path):ax.plot(path[:,0],path[:,1],color='#17846c',alpha=.7)
    bounds=np.array([pose,target,center,station]);lo=bounds.min(0)-.65;hi=bounds.max(0)+.65
    ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),xlabel='Estimated map x (m)',ylabel='Estimated map y (m)',
        title=case_id+' / online frame '+str(sample['frame'])+' ('+str(sample['time_s'])+'s)')
    ax.set_aspect('equal');ax.grid(alpha=.15);ax.legend(fontsize=8);fig.tight_layout()
    output=plots/(case_id+'_support_intersection.png');fig.savefig(output,dpi=120);fig.savefig(output.with_suffix('.svg'));plt.close(fig)
    uri='data:image/png;base64,'+base64.b64encode(output.read_bytes()).decode()
    return '<p>保存的在线估计地图与停靠轴线（灰色未知、白色空闲、黑色占据）；方块仅为轴向规划站位，不代表已通过原严格评分。</p><img style="max-width:100%;height:auto" src="'+uri+'" alt="目标中轴线与观测支撑面交点">'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    args = parser.parse_args()
    root = args.evaluation.resolve()
    manifest, summary = read_json(root/'manifest.json'), summarize(root)
    project = Path(__file__).resolve().parents[1]
    baseline = project/manifest['baseline_evaluation']
    old_manifest = read_json(baseline/'manifest.json')
    old=old_manifest['adapter_config']
    baseline_label='V7.3' if old.get('boundary_docking',{}).get('enabled') else 'V7.2' if old.get('axis_docking',{}).get('enabled') else 'V7.1' if old.get('forward_navigation',{}).get('enabled') else 'V7'
    current_label=('V7.5' if manifest['adapter_config'].get('metric_front',{}).get('enabled')
        else 'V7.4' if manifest['adapter_config'].get('continuous_docking',{}).get('enabled')
        else 'V7.3' if manifest['adapter_config'].get('boundary_docking',{}).get('enabled') else 'V7.2')
    is_r16=manifest['adapter_config'].get('method_revision','').endswith('-r16')
    if is_r16:current_label='R16'
    if old.get('method_revision','').endswith('-r16'):baseline_label='R16基准'
    audit = read_json(root/'curved_path_audit.json')
    records, cards = [], []
    plots = root/'analysis'
    plots.mkdir(exist_ok=True)
    for number, case in enumerate(manifest['cases'], 1):
        prior_number = next(i for i, c in enumerate(old_manifest['cases'], 1) if c['id']==case['id'])
        category = case['task']['target']['name']
        def rows(folder, index):
            return [json.loads(line) for line in (folder/'policy_outputs'/f'episode_{index:03d}_{category}'/'predictions.jsonl').read_text().splitlines()]
        current, prior = rows(root, number), rows(baseline, prior_number)
        result = read_json(root/'episodes'/case['id']/'result.json')
        previous = read_json(baseline/'episodes'/case['id']/'result.json')
        collision = bool(result['obstacle_contacts'] or result['obstacle_overlap_paths'])
        record = dict(case=case['id'], current=planning(current), previous=planning(prior),
            result=result, previous_result=previous,
            safe_docking_confirmed=bool(current[-1]['terminal'] and not collision),
            strict_benchmark_success=result['outcome']=='success', collision=collision)
        records.append(record)
        fig, ax = plt.subplots(figsize=(7., 5.))
        for folder, label, color in [(baseline, baseline_label, '#b8735b'), (root, current_label, '#17846c')]:
            states = np.load(folder/'episodes'/case['id']/'trajectory.npz')['states']
            ax.plot(states[:, 2], states[:, 3], label=label, color=color)
            ax.scatter(*states[-1, 2:4], color=color, s=30)
            q = states[-1, 5:9]
            heading = np.arctan2(2*(q[0]*q[3]+q[1]*q[2]), 1-2*(q[2]**2+q[3]**2))
            ax.annotate('', xy=states[-1, 2:4]+.18*np.array([np.cos(heading), np.sin(heading)]),
                xytext=states[-1, 2:4], arrowprops=dict(arrowstyle='->', color=color, lw=2))
        benchmark = case['task']['target']
        angle = benchmark['goal_yaw']
        reference_axis = np.array(benchmark['goal_xy'])+np.array([-.45, .6])[:, None]*np.array([np.cos(angle), np.sin(angle)])
        ax.plot(reference_axis[:, 0], reference_axis[:, 1], '--', color='#b7a176', alpha=.7, label='Benchmark axis (evaluation only)')
        ax.scatter(*case['task']['target']['goal_xy'], marker='*', s=100, color='#bf962b', label='Original benchmark goal')
        ax.set_aspect('equal')
        ax.set(xlabel='World x (m)', ylabel='World y (m)', title=case['id']+' / '+category)
        ax.grid(alpha=.2)
        ax.legend()
        fig.tight_layout()
        path = plots/(case['id']+'_axis_comparison.png')
        fig.savefig(path, dpi=120)
        fig.savefig(path.with_suffix('.svg'))
        plt.close(fig)
        image = 'data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()
        support=support_diagram(root,number,category,current,plots,case['id']) if current_label=='V7.3' else ''
        table = []
        for label, stats, metrics in [(baseline_label, record['previous'], previous), (current_label, record['current'], result)]:
            values = [label, str(stats['visible_plans']), str(stats['target_known_exploration_frames']),
                f"{metrics['duration_sim_s']:.1f}", f"{metrics['path_length_m']:.2f}", metrics['outcome']]
            table.append('<tr>'+''.join('<td style="padding:6px">'+html.escape(v)+'</td>' for v in values)+'</tr>')
        cards.append('<article><h3>'+html.escape(case['id'])+'</h3><div style="overflow-x:auto"><table><tr>'
            +''.join('<th style="padding:6px">'+v+'</th>' for v in ['版本','可见计划数','已知目标仍探索的帧数','仿真秒','行驶m','原严格结果'])
            +'</tr>'+''.join(table)+'</table></div><p>首次中轴线：'+str(record['current']['first_axis_s'])
            +'秒；首次多视角升级：'+str(record['current']['axis_multiview_upgrades'])
            +'次；中轴线显著修正：'+str(record['current']['axis_revisions'])+'次；站位选择：'
            +str(record['current']['station_selections'])+'次；最终选择的轴向基座站距：'
            +str(record['current']['selected_standoff_m'])+'m；近场制动接管：'
            +str(record['current']['goal_region_captured_at_s'])+'秒；单次前向靠近完成：'
            +str(record['current']['single_forward_creep_done'])+'；策略确认安全停靠：'
            +str(record['safe_docking_confirmed'])+'；当前帧因果视觉跟踪：'
            +str(record['current']['causal_tracking_frames'])+'帧；末次视觉关联：'
            +html.escape(str(record['current']['last_visual_association']))+'。</p>'
            +('<p>首次目标导向接近：'+str(record['current']['first_pursuit_s'])+'s；有接近线索却全局探索：'
                +str(record['current']['pursuit_exploration_frames'])+'帧；尚未严格三维确认的接近：'
                +str(record['current']['pursuit_without_metric_confirmation_frames'])+'帧；目标导向观测转移：'
                +str(record['current']['target_reobservation_transits'])+'次；首次选择实测障碍边界：'
                +str(record['current']['first_support_boundary_s'])+'s；首次原始C1平面参与规划：'
                +str(record['current']['first_raw_plane_planning_s'])+'s。</p>' if current_label=='V7.3' else '')
            +'<img style="max-width:100%;height:auto" src="'+image+'" alt="同初始化真实轨迹对比">'+support+'</article>')
    analysis = dict(revision=manifest['adapter_config']['method_revision'], records=records,
        strict_successes=sum(r['strict_benchmark_success'] for r in records),
        baseline_strict_successes=sum(r['previous_result']['outcome']=='success' for r in records),
        outcomes=dict(Counter(r['result']['outcome'] for r in records)),
        near_region_cases=sum(r['current']['goal_region_captured_at_s'] is not None for r in records),
        safe_docking_confirmed=sum(r['safe_docking_confirmed'] for r in records),
        collisions=sum(r['collision'] for r in records), map_audit_passed=audit['passed'],
        reused_development_cases=True, benchmark_scoring_unchanged=True,
        note='Visible plan IDs include initial routes and recovery routes. Adaptive safe station is distinct from the original strict reference endpoint. Ground truth appears only in offline metrics/plots.')
    recovery=root/'infrastructure_recovery.json'
    if recovery.exists():
        analysis['infrastructure_recovery']=read_json(recovery)
    write_json(root/'axis_docking_analysis.json', analysis)
    comparisons=[]
    for record in records:
        result=record['result']
        values=[record['case'],result['target_category'],record['previous_result']['outcome'],result['outcome'],
            f"{result['position_error_m']*100:.2f}",f"{np.degrees(result['heading_error_rad']):.2f}",
            str(record['current']['goal_region_captured_at_s'])]
        comparisons.append('<tr>'+''.join('<td style="padding:6px">'+html.escape(value)+'</td>' for value in values)+'</tr>')
    overview='<p><strong>原严格成功 '+str(analysis['strict_successes'])+'/'+str(len(records))+'；'+baseline_label+'同案例为 '+str(analysis['baseline_strict_successes'])+'/'+str(len(records))+'；碰撞 '+str(analysis['collisions'])+'。</strong> 策略内部确认停靠 '+str(analysis['safe_docking_confirmed'])+' 例，进入近距控制 '+str(analysis['near_region_cases'])+' 例；内部确认不替代原终点评分。更早退出不等于任务改善。以下失败标签记录控制器的退出原因，不构成对深度、检测或规划的单独因果归因。</p><div style="overflow-x:auto"><table><tr>'+''.join('<th style="padding:6px">'+x+'</th>' for x in ['Case','目标',baseline_label+'结果','V7.2结果','真实位置误差cm','真实朝向误差°','近距接管s'])+'</tr>'+''.join(comparisons)+'</table></div>'
    warning = '' if audit['passed'] else '<p style="background:#ffe4df;padding:12px"><strong>地图回放检查存在失败，不能视为规划预留全部通过。</strong> 原始 curved_path_audit.json 保留完整证据。</p>'
    violations=[v for episode in audit['episodes'] for v in episode['violations']]
    if violations and all(v['reason']=='invalid_precision_arrival' for v in violations):
        warning='<p style="background:#ffe4df;padding:12px"><strong>运动路径及执行/制动回放通过；到达几何复核有 '+str(len(violations))+' 处不一致，整体回放验收仍为失败。</strong> 原始 curved_path_audit.json 保留。真实严格评分与控制器内部停靠确认分别统计，不把几何复核告警改为通过。</p>'
    disagreement=root/'arrival_audit_disagreement.json'
    if disagreement.exists():
        detail=read_json(disagreement)
        observations=detail.get('independent_observations',[])
        if observations:
            sample=observations[0]
            warning+='<p>独立复核在 '+str(sample['time_s'])+'s 从保存的已验证轴线与当前C1点重算横向偏差 '+f"{abs(sample['errors']['lateral_m'])*100:.2f}"+'cm，超过4cm要求；当前图像检查本身有效。在线控制使用了此前完整SAM中心射线修正并保留的停靠中心，二者尚未消解一致性差异。本轮不改算法、阈值或评分，arrival_audit_disagreement.json 保留诊断，不能声称全部验收通过。</p>'
    block = '<section id="axis-docking"><h2>V7.2 固定中轴线与最近安全停靠</h2>'+warning+'<p>首次SAM3语义表面与估计深度给出临时中轴线；站位和执行路径由激光地图验证。普通路径前进，目标暂时漏检不返回语义探索；只有多次一致的显著几何修正或持续阻塞才重选站位。曲线剩余长度从实际跟踪段计算。</p><p>候选站距从0.5m开始，以2.5cm间隔搜索。按完整制动后的预测位姿提前接管近场控制，完整刹车后对齐，并至多执行一次短距离前向靠近。转向执行以当前已知空闲的短时轨迹和完整制动尾段为约束，每帧用新激光复核，速度按命令历史和执行器加速度估计；C1实测平面与新SAM中心射线确认目标正面，近距RGB深度无效时不伪造新深度；巡航余量保留；只有C1配准质量达标时，精细停靠采用车体外2.5cm净空，并继续要求完整已知空间、量测区间占据及制动检查。静态整段转向预留与有明确标记的实时前缀检查分别回放，历史失败不改成通过。</p><p>安全近距停靠与原测试集8cm/0.12rad终点成功分别统计，不混用成绩。本轮是重复使用案例的开发复测。轨迹箭头和基准中轴线均来自事后真实状态与评分信息，不进入控制。</p>'+''.join(cards)+'</section>'
    page = (root/'index.html').read_text()
    if current_label=='V7.3':
        block=block.replace('<h2>V7.2 固定中轴线与最近安全停靠</h2>','<h2>V7.3 目标导向接近与障碍边缘中轴线停靠</h2>'+overview.replace('V7.2结果','V7.3结果'),1)
        block+='<p>V7.3：真实SAM检出即建立目标导向接近线索，不再等待短2秒窗口内3次三维确认才结束全局探索；线索不授予ARRIVE。固定站距无效时，用已观测C1支撑障碍边界与语义目标中轴线求交，在可行走侧选带车体余量的站位。未知区域先执行目标导向观测途径点，以新位置扫描补全边界；仍检查矩形扫掠、已知空间和完整制动，严格到达需稳定目标与新图像/激光确认。</p>'
        if manifest['adapter_config']['method_revision'].endswith('-r4'):
            block+='<p>r4在生成停靠轴线前使用当前原始C1点拟合支撑平面，并将新完整SAM中心射线与实测面求交；已验证目标中轴线不能被无关边角替换。候选平面允许更宽的深度偏差搜索，候选拟合不授予几何确认；最终C1关联窗口、置信条件、原到达阈值和全部运动检查保持不变。障碍几何可先用于目标导向观测，未来站位仍须单独检查；未知空间不因此变成可行走区域。</p>'
    else:block=block.replace('<h2>V7.2 固定中轴线与最近安全停靠</h2>','<h2>V7.2 固定中轴线与最近安全停靠</h2>'+overview,1)
    if current_label=='V7.5':
        details=[]
        for record in records:
            stats=record['current']
            details.append('<p>'+html.escape(record['case'])+'：首次多视角平面 '+str(stats['first_metric_facade_s'])
                +'s；首次中轴线确认 '+str(stats['first_metric_center_s'])+'s；完整配对进场路线 '
                +str(stats['paired_complete_routes'])+'；正面确认 '+str(stats['frontal_confirmation_frames'])
                +'帧、结果 '+html.escape(str(stats['frontal_confirmation_result']))+'；安全刹停后脱困入口 '
                +str(stats['emergency_recovery_entries'])+'；完整轮廓接纳 '+str(stats['bounded_full_extent_frames'])+'帧。</p>')
        settings=manifest['adapter_config'].get('docking_transitions',{})
        observation='<p>r2在可靠的单次正面观测后，至多用2.5秒完成小角度复检；旋转不算新的米制三角化证据。</p>'
        if settings.get('source_relative_frustum_views'):
            observation=('<p>本修订先将完整SAM轮廓投影到实测目标正面，再取世界切向两侧边界的中点，'
                '避免直接使用像素框中点造成的透视偏移。有限复检先等待实际制动，制动上限 '
                +str(settings['frustum_brake_seconds'])+'s；从实测静止姿态和来源图像相机规划保留完整水平轮廓的独立视角，'
                '每段转向均通过普通已知空间和完整矩形扫掠检查。制动后的观测预算 '
                +str(settings['frustum_observation_seconds'])+'s；旋转不增加米制三角化来源数，'
                '中轴线仍需真实新图像及原独立性、一致性条件，未确认时不授予到达。</p>')
        recovery_text=('<p>普通导航受阻时，只有既有1.5cm受困恢复余量下完整刹停与前向脱困路线都通过检查，'
            '才先刹停，再从实测静止姿态重建脱困路径；脱困最终必须回到普通导航所需的已知空闲空间。</p>')
        block='<section id="axis-docking"><h2>V7.5 多视角正面几何与入口配对停靠</h2>'+warning+overview.replace('V7.2结果','V7.5结果')+'<p>RGB平移多视角估计柜体可接近正面，正面完整SAM轮廓单独确认中轴线。单高度C1不被假定与物体表面共面；C1继续提供局部配准、障碍和制动约束。完整确认后才选择入口姿态与最终站位，并检查整个已知空间中的矩形扫掠；普通导航余量保持。</p>'+observation+recovery_text+''.join(details)+''.join(cards)+'</section>'
        if manifest['adapter_config'].get('visual_tracking_extent',{}).get('enabled'):
            block+='<p>当前帧SAM视觉提示保留原80%候选覆盖规则，并允许一个受限的完整轮廓分支：至少95%已分类种子被覆盖、IoU至少0.70、面积比0.8～1.4、模型分数至少0.7。实际覆盖比例单独保存，不伪造80%。这些掩码不更新3D中心、不刷新语义种子；到达需独立几何与两次停稳后的当前图像确认。原8cm／0.12rad评分和原失败不改。</p>'
    else:
        block += '<p>近距整物体文本检测为空时，只对已确认的语义实例启用视觉提示：将先前完整SAM掩码通过当前C1实测平面投影到当前图像，再由当前帧SAM分割可见部分。跟踪置信度至少0.7、投影支持重叠至少80%，种子最长60秒；局部掩码不更新3D中心、不建立新目标、不刷新语义种子。停靠仍需两次刹车后的新图像确认和新激光平面，语义新检出与跟踪计数分开记录。</p>'
    if recovery.exists():
        event=analysis['infrastructure_recovery']
        block+='<p><strong>基础设施恢复记录：</strong>'+html.escape(event['case'])+'首次加载场景时Isaac发生Vulkan ERROR_DEVICE_LOST，在初始化、观测、动作及策略reset之前退出。保留故障日志，仅重新启动这个尚未开始的场景；前'+str(event['completed_cases_preserved'])+'例提交校验值不变，原模型服务、代码、配置、初始状态和评分不变。策略失败案例未重试。详见本目录 infrastructure_recovery.json 与 infrastructure_recovery/。</p>'
    if is_r16:
        block=('<section id="axis-docking"><h2>R16 三阶段 SLAM 导航与目标停靠</h2>'
            +warning+overview.replace('V7.2结果','R16结果')
            +'<p>C1负责定位、占据、路径及完整刹停；RGB语义负责搜索方向。SAM阳性后才估计目标深度，目标层独立于障碍图。'
             '先寻找可旋转位置并完成全景，再按严格激光地图探索与接近，最后锁定关联边缘进行有界位置和姿态修正。'
             '起步未知膨胀带许可在导航阶段撤销；到达需两张当前停稳图像。原严格评分与实用评分分别报告。</p>'
            +''.join(cards)+'</section>')
    if 'id="axis-docking"' in page:
        raise ValueError('Rebuild dashboard before regenerating this report')
    page = page.replace('<section>', block+'<section>', 1)
    page = page.replace('V6 RGB 在线地图导航', current_label+' RGB＋LiDAR 中轴线停靠')
    (root/'index.html').write_text(page)
    print(json.dumps({k:v for k,v in analysis.items() if k!='records'}))


if __name__ == '__main__':
    main()
