"""Original-start startup regression, with embedded before/after C1 dashboards."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import html
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rgbnav.evaluation import read_json,sha256,write_json
from scripts.build_r16_full_dashboard import render_case,validate_video
from scripts.embed_r16_test_report import data_uri
from scripts.report_startup_observation import inspect,braking_analysis
from scripts.report_startup_escape import check_protected


def stamp(value):
    return '未完成' if value is None else f'{value:.1f} s'


def analyze(folder):
    manifest=read_json(folder/'manifest.json');scores=read_json(folder/'full_test_analysis.json')
    previous=Path(read_json(folder/'previous_joint_escape_evidence_sha256.json')['evaluation'])
    old=read_json(previous/'startup_escape_analysis.json')
    results=[]
    for score in scores['results']:
        item=inspect(folder,score);observations=[json.loads(line) for line in
            (folder/'episodes'/score['id']/'observations.jsonl').read_text().splitlines()]
        maximum_exploration=0;maximum_resumes=0;reserved=[];peeks_after_translation=[];route_brakes=[];plans=[]
        fine_attempts=[];fine_seen=set()
        last_plan=None
        for row in observations:
            p=row['policy_prediction'];active=p.get('controller_state',{}).get('adaptive_startup',{}).get('active_observation',{})
            maximum_exploration=max(maximum_exploration,active.get('exploration_actions',0))
            maximum_resumes=max(maximum_resumes,active.get('interrupted_move_resumes',0))
            if p['reason']=='startup_observation_small_turn' and active.get('translation_actions',0)>0:
                peeks_after_translation.append(row['time_s'])
            route=active.get('goal_route',{})
            if route.get('fine_fallback_attempted'):
                key=(route.get('wall_s'),route.get('expanded_states'))
                if key not in fine_seen:
                    fine_seen.add(key);fine_attempts.append(dict(time_s=row['time_s'],**route))
            if route.get('reason')=='route_time_would_consume_panorama_reserve':reserved.append(row['time_s'])
            if p['reason']=='startup_escape_route_direction_stop':route_brakes.append(row['time_s'])
            if p['reason']=='startup_escape_route_ready' and row['time_s']!=last_plan:
                plans.append(dict(time_s=row['time_s'],**route));last_plan=row['time_s']
        last=next((row['policy_prediction']['controller_state']['adaptive_startup']
                   for row in reversed(observations)
                   if row['policy_prediction'].get('controller_state',{}).get('adaptive_startup')), {})
        item.update(exploration_actions=maximum_exploration,interrupted_move_resumes=maximum_resumes,
            fine_route_attempts=fine_attempts,
            first_peek_after_translation_s=next(iter(peeks_after_translation),None),
            first_long_route_rejected_to_preserve_panorama_s=next(iter(reserved),None),
            stopped_route_turn_observations=len(route_brakes),route_plans=plans,
            final_startup_diagnostics=last,position_error_m=score['position_error_m'],
            heading_error_rad=score['heading_error_rad'],duration_sim_s=score['duration_sim_s'])
        results.append(item)
    result=dict(scope=manifest['scope'],physical_executions=len(results),
        distinct_previously_inspected_initial_states=len(results),
        stage_one_handovers=sum(r['complete_panorama_handover'] for r in results),
        strict_successes=scores['strict_successes'],practical_successes=scores['practical_successes'],
        collisions=scores['collisions'],results=results,previous_results=old['results'],
        previous_evaluation=str(previous),braking_failures=braking_analysis(folder,manifest),
        old_evidence_unchanged=True,extra_free_space_written_by_planner=False,
        time_estimates_are_predictions_not_deadline_guarantees=True)
    history=folder/'engineering_iterations.json'
    if history.exists():
        result['engineering_iterations']=[{k:v for k,v in entry.items() if k!='protected_sha256'}
            for entry in read_json(history)['iterations']]
    remaining=folder/'remaining_127_diagnosis.json'
    if remaining.exists():
        result['remaining_127_diagnosis']={k:v for k,v in read_json(remaining).items()
                                           if k!='final_observation'}
    write_json(folder/'startup_escape_analysis.json',result)
    return manifest,scores,result,previous


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--evaluation',type=Path,required=True)
    args=parser.parse_args();folder=args.evaluation.resolve();check_protected(folder)
    manifest,scores,analysis,previous=analyze(folder)
    for name,digest in manifest['evaluation_source_sha256'].items():assert sha256(ROOT/name)==digest
    results=analysis['results'];old={row['id']:row for row in analysis['previous_results']}
    with ProcessPoolExecutor(max_workers=3) as pool:
        receipts=list(pool.map(render_case,[str(folder)]*len(results),range(1,len(results)+1)))
    validation=[validate_video(folder,receipt,result) for receipt,result in zip(receipts,scores['results'])]
    write_json(folder/'dashboard_validation.json',dict(passed=True,videos=validation))
    page=['<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>启动脱困：耗时约束与换位补扫</title><style>'
        'body{max-width:1320px;margin:auto;padding:24px;font:16px system-ui;line-height:1.65;color:#172334}'
        'video{display:block;width:100%;aspect-ratio:80/33;background:#101722}'
        'article{margin:26px 0;padding:16px;border:1px solid #cdd8e4;border-radius:8px}'
        'table{border-collapse:collapse;width:100%}td,th{padding:8px;border-bottom:1px solid #ccd;text-align:left}'
        '.scroll{overflow:auto}code{overflow-wrap:anywhere}a{color:#1465ad}h1{font-size:26px}h2{font-size:21px}</style>'
        '<h1>启动脱困：耗时约束与换位补扫</h1>',
        f'<p>完整环视交接 {analysis["stage_one_handovers"]}/{len(results)}；严格成功 '
        f'{analysis["strict_successes"]}/{len(results)}；实用成功 {analysis["practical_successes"]}/{len(results)}；'
        f'碰撞 {analysis["collisions"]}/{len(results)}。</p>',
        '<p>112上一轮找到58 cm路径，却含7次原地转向，30秒时尚未走完。127后退约2.2 cm后，'
        '换位补扫被关闭，局部评分又拒绝全部暂时降分动作，7.4秒提前结束。</p>',
        '<p>本轮在当前C1地图上生成并完整检查空间路径，再尝试用一段或两段精确圆弧替换碎片路径，按预计执行秒数排序。'
        '为完整环视及停稳重验预留10.5秒；预计来不及完成的长路线不启动，改选安全短移动后读取新扫描。'
        '转向进入原到位容差就主动制动，曲率较大时同步限制线速度，保持标称曲率。预计耗时不等于时限保证，'
        '有界搜索失败也不证明物理上无路。</p>',
        '<p>换位停稳后重新开放左右安全补扫。正常改善动作不存在时，可选择最多2次未访问、能增加观测或连续转角的短连接，'
        '允许评分暂时降低；仍计入原6次补扫、4次平移或路径启动、2次倒车机动的预算。'
        '预期信息收益仅用于排序，只有真实新C1扫描才能更新地图。</p>',
        '<p>仅起点不能安全环视时启用。车体、障碍余量、未知空间、原生指令租约与全部提前刹停检查保持；'
        '总平移60 cm、倒车20 cm、半径45 cm、启动30秒保持。起点已安全则直接环视，第二、三阶段不开放倒车。'
        '最终仍需实际完成约2π、覆盖至少11/12方向并通过交接检查。</p>',
        f'<p>本轮{len(results)}个已查看的原test起点，原初始化与120秒协议保持；严格8 cm／0.12 rad，实用20 cm／0.30 rad，'
        '均要求自主停稳、目标可见、无碰撞及无策略失败。属于开发回归，不能当作新留出集。'
        '推理时物理暂停，仿真时间不代表实机墙钟实时控制。</p>',
        '<p>每段视频同步包含RGB与目标掩码、C1雷达、占据与规划地图、语义图、实际与参考轨迹。'
        '真值轨迹只用于事后评分与展示。下方新旧视频均内嵌，HTML可独立离线播放。</p>',
        '<div class="scroll"><table><tr><th>案例</th><th>旧／新环视交接</th><th>补扫／平移／倒车</th>'
        '<th>新严格／实用</th><th>新位置／朝向误差</th></tr>']
    settings=manifest['adapter_config']['startup_active_observation']
    if settings.get('progressive_peeks'):
        page.insert(6,'<p>换位后的补扫可沿仍有新视角的一侧继续，不强制回到已观察的对称端点；'
            '只按当前已检查可达的转角终点预测收益，不给越过未知边界的未来视角加分。'
            '离预选终点仍较远时，提前停车另需15 mm旋转余量；否则继续已检查的路径。'
            '完整环视也比较0.1／0.06 rad/s的原生安全候选，低速的新角度进展可刷新停滞计时，'
            '已覆盖范围内摆动不能刷新；完整交接标准保持。</p>')
    if settings.get('clearance_exploration'):
        page.insert(7,'<p>沿倒退方向扩展补扫时优先新视角，前移后保留成对补扫；'
            '若安全的新补扫候选全部缺失，仍比较先小转向再平移的连接。'
            '短探索的排序另考虑与实际占据单元的距离，使用距离场插值识别2 cm退让的间距收益，'
            '允许暂时降低整圈覆盖或可见未知面积。距离场只参与排序，未知车体区域仍不能通过安全门。'
            '停稳补扫后继续同方向倒车不重复消耗机动次数；实际前进后再倒车才是新机动。'
            '2次倒车机动、20 cm累计倒车和4次移动启动上限均保留。</p>')
    if settings.get('fine_route_fallback'):
        page.insert(8,'<p>粗连接搜索失败或预计耗时过长时，使用15 mm位置分辨率、0.10 rad朝向步长重搜，'
            '前进原语2.5 cm、后退原语2 cm，状态键保留方向与倒车机动次数。'
            '精细分支最多5000状态、30秒搜索墙钟，仍是有界搜索；每条边及终点整圈按原C1安全门重验。'
            '规划墙钟不同于物理启动的30秒上限，同步推理期间物理暂停。'
            '只读旧图曾发现约20.6 cm、预计7.1秒的连接，这项规划证据本身不算物理成功。</p>')
    if settings.get('precise_short_moves'):
        page.insert(9,'<p>短移动按目标长度的10%以内判定到位，最高仍为原8 mm容差；'
            '接近短终点时补充0.01 m/s候选，所有租约与提前刹停分支照常认证。'
            '避免把2 cm计划在只走约1.2 cm时提前结束，从而使实际观察位置与评分终点错位。'
            '动作超时与总距离预算保持。</p>')
    if settings.get('resume_interrupted_moves'):
        page.insert(10,'<p>短移动被当前安全门打断后，先停稳并取得至少三帧新扫描；'
            '若原目标尚未到达，完整剩余扫掠及新原生租约都通过，才补完原目标。'
            '不会把剩余约1 cm丢弃后重新要求至少2 cm的新移动，也不重置原4秒动作超时。'
            '每个短步最多两次重观测续行，方向、终点与原动作预算保持，新的障碍会阻止续行。</p>')
    if settings.get('require_fine_goal_arrival'):
        page.insert(11,'<p>精细连接需到预选终点2 cm范围内才允许提前转入环视。'
            '上一轮112在距目标约9.5 cm处凭当时C1证据提前开始环视，转到约5.03 rad时再受阻，搬位后超时。'
            '本轮保留精细规划选择的位置，避免在尚未走完较紧的连接时过早切换；后续每条指令仍按新地图认证。</p>')
    for row in results:
        before=old[row['id']]
        page.append(f'<tr><td><a href="#video-{row["id"]}">{row["id"]} · {row["target"]}</a></td>'
            f'<td>{stamp(before["complete_panorama_handover_s"])}／{stamp(row["complete_panorama_handover_s"])}</td>'
            f'<td>{row["turn_actions"]}／{row["translation_actions"]}／{row["reverse_actions"]}</td>'
            f'<td>{row["strict_outcome"]}／{row["practical_outcome"]}</td>'
            f'<td>{100*row["position_error_m"]:.2f} cm／{row["heading_error_rad"]:.3f} rad</td></tr>')
    page.append('</table></div><p>以上是各版本各一次完整执行。异步感知时序可能影响后续导航，不能仅凭单次差异严格归因，'
                '也不能把启动交接等同于完整导航成功。旧评分与归档全部保留。</p>')
    if analysis.get('remaining_127_diagnosis'):
        diagnosis=analysis['remaining_127_diagnosis']
        assert all(diagnosis['ordinary_obstacle_and_risk_sweep'])
        assert not all(diagnosis['exact_known_body_sweep'])
        page.append('<p>127剩余失败已按最后一张C1地图分解：2 cm倒退的普通障碍与风险扫掠通过，'
            '但约1 cm后车体覆盖区域缺少原要求的已知自由证明，故原生启动安全门仍拒绝。'
            '当前存在11处已知整圈旋转候选，粗／细搜索均未找到与当前位置相连的已认证路径。'
            '6次补扫、2次探索已用完，3次移动与1次倒车机动仍未形成完整环视条件；'
            '安全的2.5／5 cm前进候选又降低当前评分，不能把它当作已经解决。'
            f'<a download="remaining_127_diagnosis.json" href="{data_uri(folder/"remaining_127_diagnosis.json","application/json")}">下载安全门分解</a>。'
            '有界搜索失败与自由证据缺口不能证明物理上不存在路径。</p>')
    if analysis.get('engineering_iterations'):
        page.append('<details><summary>保留的中间工程轮次与失败</summary><div class="scroll"><table>'
            '<tr><th>轮次</th><th>已完成执行</th><th>未计分中止</th></tr>')
        count=0
        for entry in analysis['engineering_iterations']:
            count+=len(entry['completed_results'])
            labels='；'.join(f'{r["id"]}: {r["outcome"]}／{r.get("practical_outcome","-")}'
                            for r in entry['completed_results'])
            page.append(f'<tr><td>{html.escape(Path(entry["evaluation"]).name)}</td>'
                f'<td>{html.escape(labels)}</td><td>{len(entry["partial_executions"])}</td></tr>')
        page.append('</table></div>'
            f'<p>表内{count}次执行与本轮{len(results)}次执行均复用同四个旧初始状态，'
            '不能按独立新任务累计。中间轮次包括112部分环视后搬位超时，以及观察动作预算耗尽等失败；'
            '原始结果、视频和源码均保留，未覆盖为本轮结果。</p></details>')
    media=[]
    def video(source,row,prefix,title):
        key=row['id'];receipt=read_json(source/'episodes'/key/'dashboard_receipt.json')
        file=source/receipt['dashboard'];poster=source/'episodes'/key/'dashboard_preview.jpg';tag=prefix+key
        page.extend([f'<article id="video-{tag}"><h2>{html.escape(title)}</h2>',
            f'<p>完整环视：{stamp(row["complete_panorama_handover_s"])}；'
            f'严格／实用：{row["strict_outcome"]}／{row["practical_outcome"]}。</p>',
            f'<video data-case-id="{tag}" controls playsinline preload="none" '
            f'poster="{data_uri(poster,"image/jpeg")}" src="{data_uri(file,"video/mp4")}"></video>'])
        media.append(dict(id=tag,frames=receipt['frames'],duration_s=receipt['frames']/10,
            width=1280,height=528,source=str(file),sha256=sha256(file)))
    for row in results:
        video(folder,row,'',f'{row["id"]} · {row["target"]} · 本轮完整导航')
        page.append('<details><summary>选向与阶段记录</summary><div class="scroll"><table>'
            '<tr><th>仿真秒</th><th>动作／阶段</th><th>速度 v／w</th></tr>')
        for event in row['events']:
            page.append(f'<tr><td>{event["time_s"]:.1f}</td><td>{html.escape(event["reason"])}</td>'
                        f'<td>{event["command_vw"]}</td></tr>')
        page.append('</table></div>')
        for decision in row['decisions']:
            page.append(f'<p>{decision["time_s"]:.1f} s：<code>{html.escape(str(decision["chosen"]))}</code></p>')
        page.append('</details></article>')
        video(previous,old[row['id']],'previous-',f'{row["id"]} · 上一轮 v6 对照')
        page.append('</article>')
    page.append(f'<p><a download="startup_escape_analysis.json" '
        f'href="{data_uri(folder/"startup_escape_analysis.json","application/json")}">下载逐次分析</a> · '
        f'<a download="manifest.json" href="{data_uri(folder/"manifest.json","application/json")}">下载冻结协议</a></p></html>')
    index=folder/'index.html';index.write_text(''.join(page))
    write_json(folder/'embedded_media_validation.json',dict(embedded_videos=len(media),videos=media,
        video_size=[1280,528],report_sha256=sha256(index),report_bytes=index.stat().st_size))
    check_protected(folder)
    print(json.dumps(dict(report=str(index),embedded_videos=len(media),handovers=analysis['stage_one_handovers'])))


if __name__=='__main__':main()
