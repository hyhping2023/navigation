"""Combine completed parameter trials into the standalone video/cloud review."""
import argparse,base64,gzip,hashlib,html,json,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'depth_method/scripts'),str(ROOT/'depth_method')]
from report_depth_v2_native import build as native_report
from build_depth_v2_full36_embedded import measured_clouds,presentation_clock,sha
from analyze_depth_v2_optimization import analyze


def experiment_findings(root,cases):
    """Keep the measured outcomes beside the media, including failed trials."""
    results=json.loads((root/'results_summary.json').read_text())
    native={(c['summary']['run'],c['summary']['case']):c['summary'] for c in cases}
    names=dict(center='提示词＋居中补采',support='增加初始支撑面筛选',
               entry='再稳定中间入口',tracking='再修复近距离目标刷新')
    cells=[];screen=[]
    for r in results['screening_60s']:
        confirmed=r['first_target_confirmed_s']
        screen.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [
            r['run']+' · '+r['variant'],'—' if confirmed is None else f'{confirmed:.1f} s',
            r['acquisition_active_frames'],r['outcome']])+'</tr>')
    for r in results['followup_120s']:
        confirmed=r['first_target_confirmed_s']
        measured=native[(r['run'],r['case'])]
        stage3=measured['stage3_s']
        cells.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [
            r['run']+' · '+names.get(r['variant'],r['variant']),r['case'],
            '—' if confirmed is None else f'{confirmed:.1f} s',
            '—' if stage3 is None else f'{stage3:.1f} s',f"{measured['sim_seconds']:.1f} s",
            '通过' if r['strict'] else '未通过',r['outcome']])+'</tr>')
    execution=json.loads((root/'support_execution_diagnostics_eval_only.json').read_text())
    pose=json.loads((root/'old_collision_pose_review_eval_only.json').read_text())
    final_errors=[r['final_translation_m'] for r in pose['cases']]
    relative=json.loads((root/'old_collision_relative_pose_review_eval_only.json').read_text())
    lag_errors=[r['translation_m']['p95'] for c in relative['cases'] for r in c['source_to_current_relative_error'] if r['lag_s']==5.]
    control=analyze(root)
    late=[r for r in control['cases'] if r['variant']=='tracking']
    switching='；'.join(('门口 05' if r['case']=='door_cold_start_05' else '操作区 06')+
        f"：入口已准备后退回未准备 {len(r['entry_prepared_to_unprepared_times_s'])} 次、进入摆正子阶段 {r['entry_heading_phase_entries']} 次"
        for r in late)
    return ('<section class="card"><h2>本轮实验结果与调整依据</h2>'
        f"<p>{results['actual_native_executions']} 次原生执行，反复使用 2 个已查看旧起点。"
        '前四次为 60 秒筛查；下表为四组各两例的 120 秒复测，不合并为同一版本成功率。</p>'
        '<div style="overflow-x:auto"><table style="width:100%;border-collapse:collapse;text-align:left">'
        '<thead><tr><th>候选</th><th>用例</th><th>首次完整目标锚定</th><th>进入阶段三</th><th>结束仿真时刻</th><th>原严格评分</th><th>原终态</th></tr></thead>'
        '<tbody>'+''.join(cells)+'</tbody></table></div>'
        '<details style="margin-top:12px"><summary>前四次 60 秒筛查：动作是否真正触发</summary>'
        '<div style="overflow-x:auto"><table style="width:100%;text-align:left"><thead><tr><th>配置</th>'
        '<th>首次完整锚定</th><th>获取动作生效帧数</th><th>原终态</th></tr></thead><tbody>'+''.join(screen)+'</tbody></table></div>'
        '<p>hold 触发一次停稳补采；center 在取得锚点前没有触发居中补采，后续选用它只是沿用配置名。'
        '不能把该次重复的差异归因为居中动作有效，也不能把这轮筛选当成可靠的最优参数结论。</p></details>'
        '<p>42 张旧 RGB 做了 126 次真实 SAM3 提示词查询。门口 05 的 22 张抽样图中，'
        '0.45 阈值下 cutting board 有 3 张检出，wooden cutting board 有 13 张检出。'
        '没有人工分割真值，这些是检出频次，不是准确率。新对照重复也在 30 秒取得锚点，存在运行波动。</p>'
        '<p>检出目标并不保证接近面正确：早期候选锚定了约 3 厘米高的支撑区域，名义停靠位仍有实测障碍。'
        '新增筛选要求首次建锚的支撑面高差至少 6 厘米，并延后占据落位的锚定；'
        '随后发现近距离只剩约 5 厘米可见支撑面时，这项条件会阻断目标刷新，最后一组将其限定在首次建锚。</p>'
        f"<p>支撑面候选的门口运行事后核对：阶段二接收端下发纯转向指令约 {execution['applied_turn_only_s']:.1f} 秒，"
        f"前进指令约 {execution['applied_forward_s']:.1f} 秒；这不等于底盘无惯性时的实际运动时长。稳定中间入口只减少目标变化影响，"
        '不能直接证明通行更快；请对照各组完整视频及原终态。运动仍逐条检查当前地图与全部提前制动。</p>'
        '<p>最后一组的原始阶段记录：'+switching+'。这些是状态切换计数，不把子目标完成当作任务完成。</p>'
        f"<p>旧全量的 12 个碰撞记录另做事后定位检查：固定起始位姿对齐、无轨迹拟合，碰撞前末次观测的全局 XY 误差为 {min(final_errors)*100:.1f}–{max(final_errors)*100:.1f} 厘米；"
        f"各例 5 秒来源到当前位姿的相对 XY 误差 P95 为 {min(lag_errors)*100:.1f}–{max(lag_errors)*100:.1f} 厘米。"
        '均为事后 GT 评价，未输入控制器。全局误差本身不能证明碰撞原因，但相对误差说明历史切片融合的定位质量也需要单独修复，不能只调 SAM3。</p>'
        '<p class="muted">这批实验没有验证全部 36 例，也没有解决原全量中 12 例碰撞的通用问题。'
        '两个名义切面以外的完整高度仍不检查；实机、实时性与泛化尚未验收。默认版本、原评分和旧失败均保留。</p></section>')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);a=parser.parse_args();root=a.root.resolve()
    native_report(root)
    source=(root/'Two_Plane_SAM3_Native_Report.html').read_text().split('<script>const DATA=',1)[1]
    cases,_=json.JSONDecoder().raw_decode(source)
    template=(ROOT/'depth_method/report_assets/full36_embedded.html').read_text()
    template=template.replace('深度 V2 · 36 例视频与切片点云','深度 V2 · 目标获取优化实验')
    template=template.replace('36 例导航 · 视频与双高度切片点云','目标获取优化 · 对照视频与双高度切片点云')
    template=template.replace('DEPTH V2 / ORIGINAL 36 CASES / OFFLINE REVIEW','DEPTH V2 / PARAMETER EXPERIMENTS / OFFLINE REVIEW')
    template=template.replace('已完成原生运行','原生实验执行次数').replace('原评分严格通过','120 秒复测：严格通过').replace('原评分实用通过','120 秒复测：实用通过')
    template=template.replace('<option value="door_cold_start">门口 · 12 例</option><option value="station_transfer_continuous_session">连续转移 · 12 例</option><option value="desk_random_cold_start">课桌 · 6 例</option><option value="workarea_random_cold_start">操作区 · 6 例</option>',
        '<option value="baseline">原版对照</option><option value="prompt">只改提示词</option><option value="hold">提示词＋停稳补采</option><option value="center">提示词＋居中补采</option><option value="support">提示词＋支撑面筛选</option><option value="entry">支撑面＋稳定入口</option><option value="tracking">入口＋近场跟踪修正</option>')
    template=template.replace("m.name.startsWith(group)","m.group===group")
    template=template.replace("$('caseTitle').textContent=s.case;","$('caseTitle').textContent=s.display_case_label||s.case;")
    template=template.replace("const task=snapshot.task||{};for(const[p,label,color]",
        "const task=snapshot.task||{};if(task.measured_surface_xyz&&task.measured_surface_normal_xy){const s=task.measured_surface_xyz,n=task.measured_surface_normal_xy;path([s,[s[0]+n[0]*.35,s[1]+n[1]*.35,s[2]]],'#71fff0',3);const v=project(s);ctx.fillStyle='#71fff0';ctx.font='12px system-ui';ctx.fillText('S 支撑面法向',v[0]+7,v[1]+15)}for(const[p,label,color]")
    template=template.replace("const count=MANIFEST.length;","const count=MANIFEST.length,full=MANIFEST.filter(m=>m.budget===120);")
    template=template.replace("MANIFEST.filter(m=>m.strict).length+' / '+count","full.filter(m=>m.strict).length+' / '+full.length")
    template=template.replace("MANIFEST.filter(m=>m.practical).length+' / '+count","full.filter(m=>m.practical).length+' / '+full.length")
    template=template.replace('独立候选 rgbd-v2-two-plane-native-dev-v6','以 v6 为对照的独立目标获取候选')
    template=template.replace('每例预算 120 仿真秒，同步推理会暂停物理时间。',
        '前四组各 60 秒筛查，随后四组各两例 120 秒复测；两种预算分开报告。同步推理暂停物理时间。所有起点均来自已查看旧 case，不是留出集。')
    template=template.replace('<section class="card"><div class="toolbar"><label>分组 ',
        experiment_findings(root,cases)+'<section class="card"><div class="toolbar"><label>分组 ')
    template=template.replace("m.name==='door_cold_start_05'","m.name.startsWith('door_cold_start_05')&&m.group==='tracking'")
    before,after=template.split('__PAYLOADS__');manifest=[];receipts=[]
    output=root/'Optimization_Embedded.html'
    with output.with_suffix('.partial').open('w') as stream:
        stream.write(before)
        for i,data in enumerate(cases):
            s=data['summary'];run=root/s['run'];experiment=json.loads((run/'experiment.json').read_text());label=experiment['variant'];folder=run/'native'/s['case']
            s['final_scoring_eval_only']=json.loads((folder/'scoring_eval_only.json').read_text())
            configuration=json.loads((folder/'derived_config.json').read_text());settings=configuration['development']['stage2_navigation']
            s['experimental_configuration']=dict(semantic_experiment=settings.get('semantic_experiment'),
                support_surface_experiment=settings.get('support_surface_experiment'),
                target_acquisition=settings['depth_v2'].get('target_acquisition'),
                entry_goal_commit=settings['depth_v2'].get('entry_goal_commit'),
                threshold=configuration['perception']['threshold'],confirmation_observations=configuration['perception']['confirmation_observations'])
            video=data.pop('video').split(',',1)[1];clouds,receipt=measured_clouds(folder,data['snapshots'])
            data['clouds']=clouds;data['summary']['display_case_label']=f"{s['run']} · {label} · {s['case']} · {experiment['native_seconds_limit']} s"
            data=presentation_clock(data,folder)
            packed=gzip.compress(json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode(),compresslevel=6,mtime=0)
            stream.write(f'<script type="application/octet-stream" id="payload-{i}">'+base64.b64encode(packed).decode()+'</script>\n')
            stream.write(f'<script type="application/octet-stream" id="video-{i}">'+video+'</script>\n')
            manifest.append(dict(index=i,name=s['case']+' · '+s['run']+' · '+label,group=label,budget=experiment['native_seconds_limit'],
                strict=s['strict'],practical=s['practical'],collision=s['contacts'],outcome=s['outcome'],sim_seconds=s['sim_seconds'],frames=s['frames']))
            receipts.append(dict(run=s['run'],case=s['case'],video_sha256=hashlib.sha256(base64.b64decode(video)).hexdigest(),**receipt))
        stream.write(after.replace('__MANIFEST__',json.dumps(manifest,ensure_ascii=False,separators=(',',':'))))
    output.with_suffix('.partial').replace(output)
    receipt=dict(scope='known_case_parameter_comparison_visual_export',cases=manifest,sources=receipts,output=str(output),
        bytes=output.stat().st_size,sha256=sha(output),new_navigation_executions_in_export=0,external_assets_required=False)
    (root/'embedded_report_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(output=str(output),cases=len(cases),bytes=output.stat().st_size)),flush=True)


if __name__=='__main__':main()
