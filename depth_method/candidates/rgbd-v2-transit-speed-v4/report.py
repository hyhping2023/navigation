"""Export new-map runs using the existing embedded video/cloud/map template."""
import argparse
import base64
import gzip
import hashlib
import html
import json
import os
import re
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.dont_write_bytecode=True
FROZEN=Path(__file__).resolve().parent/'source'
sys.path[:0]=[str(FROZEN/'depth_method'),str(FROZEN/'our_method')]
# Projection and filtering must come from the selected release.
from femto_dev.navigation import NativeAdapter
sys.path.insert(0,str(ROOT/'depth_method/scripts'))
from report_depth_v2_full_height import case_data,template_for_single_map
from report_depth_v2_staged_approach import camera_template,ray_template,TIMELINE
from add_ray_obstacle_overlay import label_cloud,enhance
from fix_cloud_view_orientation import embed_camera
from report_depth_v2_continuous_transit import motion_metrics


def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve();plan=read(out/'experiment_plan.json')
    inputs=read(ROOT/'classroom_scene/maps/scanned_kitchen_v1/cases20.json')
    definitions={c['id']:c for c in inputs['cases']}
    gate_path=out/plan.get('engineering_gate_path','engineering/engineering_gate.json')
    gate=read(gate_path) if gate_path.exists() else {}
    view=out/'report_inputs';(view/'native').mkdir(parents=True,exist_ok=True)
    datasets=[];manifest=[];receipts=[];results=[];rows=[]
    for name in plan['cases']:
        folder=out/'runs'/name/'native'/name
        target=view/'native'/name
        if folder.exists() and not target.exists():target.symlink_to(folder,target_is_directory=True)
        result=read(folder/'result.json') if (folder/'result.json').exists() else None
        score=read(folder/'scoring_eval_only.json') if result else None
        replay_path=out/'audits'/(name+'_lease_replay.json')
        replay=read(replay_path) if replay_path.exists() else dict(passed=None,status='not_run')
        decisions=[json.loads(line) for line in (folder/'decisions.jsonl').read_text().splitlines()] if (folder/'decisions.jsonl').exists() else []
        failure=read(folder/'failure.json') if (folder/'failure.json').exists() else None
        if failure is None:
            scheduling=out/'runs'/name/'native'/(name+'_scheduler_launch.json')
            if scheduling.exists():failure=read(scheduling).get('infrastructure_failure')
        finished_attempt=(out/(name+'_execution_receipt.json')).exists()
        has_data=bool(decisions and list((folder/'maps').glob('*.npz')) and (result or finished_attempt))
        if has_data:
            partial=None if result else dict(policy_revision=plan['revision'],outcome='incomplete_native_execution',
                sim_seconds=decisions[-1]['observation_time_s'],wall_seconds=None,frames=len(decisions),
                semantic_calls=decisions[-1].get('actual_semantic_calls',0),max_native_center_drift_m=None,leg_results=[])
            data,movie,receipt=case_data(view,name,dict(lease_replay=replay),partial_result=partial)
            receipt['obstacle_labels']=label_cloud(data,folder)
            receipt['same_frame_camera']=embed_camera(data,folder)
            timing_fixes=[]
            for snapshot in data['snapshots']:
                row=next(r for r in decisions if r['observation_sequence']==snapshot['sequence'])
                evidence_time=snapshot.get('map_evidence_time_s',snapshot['time_s'])
                observation_time=row['observation_time_s']
                if abs(snapshot['time_s']-observation_time)>1e-7:
                    timing_fixes.append(dict(sequence=snapshot['sequence'],recorded_map_evidence_time_s=evidence_time,
                        actual_observation_time_s=observation_time,stored_map_labels_changed=False))
                # Lost tracking freezes the map clock. Keep that evidence
                # timestamp but present its snapshot only when it was saved;
                # otherwise a later terminal status appears in an earlier frame.
                snapshot['map_evidence_time_s']=evidence_time
                snapshot['time_s']=observation_time
                snapshot['tracking_valid']=row['tracking']['tracked']
                staging=row.get('depth_v2',{}).get('staged_approach',{}).get('staging_goal_se2')
                if row['stage']==2 and staging is not None and snapshot.get('task'):
                    snapshot['task']['staging_pose_se2']=staging
            receipt['display_snapshot_clock_alignment']=timing_fixes
            data['transit_trace']=[dict(time_s=r['observation_time_s'],stage=r['stage'],status=r['status'],
                applied=r['receiver_applied_vw'],requested=r['command_vw'],checker_reason=r.get('checker_reason'),
                task=r.get('task_navigation'),goal_category=r.get('goal_category'),leg=r.get('leg'),
                transit=r.get('depth_v2',{}).get('continuous_transit'),staged=r.get('depth_v2',{}).get('staged_approach'),
                blocker=r.get('blocking_volume')) for r in decisions]
            data['summary'].update(scene='scanned_kitchen_v1',task=definitions[name]['task_zh'],
                complete_navigation=result is not None,new_map_run=True,GT_policy_input=False)
            i=len(datasets);datasets.append((data,movie));receipts.append(receipt)
            manifest.append(dict(index=i,name=name,group='transfer' if definitions[name]['source_station'] else 'cold',
                strict=None if score is None else score['strict_success'],practical=None if score is None else score['practical_success'],
                collision=None if result is None else bool(result['contacts']) or result['outcome']=='collision',
                outcome=data['summary']['outcome'],sim_seconds=data['summary']['sim_seconds'],frames=len(decisions)))
        state=result['outcome'] if result else '运行中' if decisions and not finished_attempt else '原生未完成' if decisions else '初始化失败' if failure else '未执行'
        row=dict(case=name,task=definitions[name]['task_zh'],outcome=state,complete_result=result is not None,
            source_station=definitions[name]['source_station'],source_completed=score.get('source_completed') if score else None,
            second_leg_started=any(r.get('leg',0)>0 for r in decisions),
            strict=score['strict_success'] if score else None,practical=score['practical_success'] if score else None,
            contacts=(int(bool(result['contacts']) or result['outcome']=='collision') if result else None),
            frames=len(decisions),sim_seconds=result['sim_seconds'] if result else None,
            semantic_calls=result['semantic_calls'] if result else decisions[-1].get('actual_semantic_calls',0) if decisions else 0,
            stage2=any(r['stage']==2 for r in decisions),stage3=any(r['stage']==3 for r in decisions),
            lease_replay=replay,failure=failure)
        results.append(row)
        flag=lambda v:'未评分' if v is None else '通过' if v else '失败'
        values=[name,definitions[name]['task_zh'],state,flag(row['strict']),flag(row['practical']),
            '未评分' if row['contacts'] is None else row['contacts'],f"{row['sim_seconds']:.1f}" if row['sim_seconds'] is not None else '—',
            row['frames'],row['semantic_calls']]
        rows.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in values)+'</tr>')
    summary=dict(scene='scanned_kitchen_v1',policy=plan['revision'],planned=len(plan['cases']),
        completed_results=sum(r['complete_result'] for r in results),strict=sum(r['strict'] is True for r in results),
        practical=sum(r['practical'] is True for r in results),collisions=sum(r['contacts'] or 0 for r in results),
        unscored=sum(not r['complete_result'] for r in results),semantic_calls=sum(r['semantic_calls'] for r in results),
        stage2_cases=sum(r['stage2'] for r in results),stage3_cases=sum(r['stage3'] for r in results),
        all_engineering_checks_passed=gate.get('all_checks_passed',False),engineering_total=gate.get('total'),
        engineering_passed=gate.get('passed'),all_safety_replays_passed=bool(results) and all(r['complete_result'] and r['lease_replay'].get('passed') is True for r in results),
        automatic_retries=0,real_time_accepted=False,hardware_accepted=False,old_scores_rewritten=False,cases=results)
    write(out/'navigation_summary.json',summary)
    intro='<section class="card"><h2>新教室地图 · 目标定位后加速</h2><p>独立开发候选rgbd-v2-transit-speed-dev-v4：未知目标探索保留原0.12米/秒、0.6米连续子目标及0.3米前视。已建立三维目标的接近段才使用最高0.15米/秒、最长0.9米子目标及0.35米前视；原搜索几何保持。快速段采用固定的虚拟方向前视，避免子目标末端急转；实际到达半径、停稳观察、偏离和全部运动／制动检查保持。阶段三保持0.03米/秒；不改变地图、目标门槛、评分和45／120秒预算。沿用17盏灯EV+6和固定初态，不传送、不预置地图。</p>'
    intro+='<p>此前全程加速候选已实际运行一次：47.8秒首次配准拒绝，55.8秒以重定位失败终止，559帧、66次SAM、零接触，严格0/1；失败没有重算。<a href="../kitchen20_transit_speed_20261109_v4/index.html">上一候选完整视频／点云／地图</a> · <a href="../kitchen20_yaw_recovery_20261108_v4/index.html">原0.12米/秒基线完整报告</a>。</p>'
    intro+=f'<p>计划{summary["planned"]}例；完整结果{summary["completed_results"]}例，严格{summary["strict"]}例，实用{summary["practical"]}例；未评分{summary["unscored"]}例。阶段二{summary["stage2_cases"]}例、阶段三{summary["stage3_cases"]}例，实际SAM调用{summary["semantic_calls"]}次。完整结果的碰撞命中{summary["collisions"]}例；未完成部分不计零碰撞通过。</p>'
    intro+=f'<p>冻结版本完整工程检查：{gate.get("passed","未结束")}/{gate.get("total","—")}；all_checks通过：{gate.get("all_checks_passed",False)}，无同步豁免。原五例启动失败记录保留。逐指令及提前制动回放全部通过：{summary["all_safety_replays_passed"]}。每例总预算120仿真秒、启动45秒，连续转移包含前置任务；原评分、4厘米余量、无倒车和无GT策略输入保持。同步推理暂停物理，不代表实机或墙钟实时验收。</p>'
    intro+='<div style="overflow:auto"><table style="border-spacing:10px"><thead><tr>'+''.join('<th>'+s+'</th>' for s in ['用例','任务','终态','严格','实用','碰撞','仿真秒','帧数','SAM'])+'</tr></thead><tbody>'+''.join(rows)+'</tbody></table></div>'
    intro+='<p>以下地图、点云和语义掩码均来自本轮因果日志，视频按原始帧完整生成；区间外地板不会抬高。绿色是实测射线穿过且无区间内障碍终点的规划标签，不是完整三维体积已测空证明。旧门口09的成绩不归给本图。</p><p><a href="experiment_plan.json">预登记</a> · <a href="navigation_summary.json">结果JSON</a> · <a href="'+html.escape(os.path.relpath(gate_path,out))+'">工程检查</a> · <a href="../kitchen20_v1/index.html">20例设置报告</a></p></section>'
    if (out/'control_startup_comparison.json').exists():
        boot=read(out/'control_startup_comparison.json')
        intro+=f'<section class="card"><h2>独立控制启动依赖</h2><p>继承同一控制实现的模块导入测量（本轮未重测）：{boot["baseline_import_s"]:.2f}秒 → {boot["candidate_import_s"]:.2f}秒。接收端不再加载视觉策略、配准和地图；深度侧轻量租约与原共享实现逐项比对，雷达126份来源保持原字节；实际运动几何认证仍调用原公式与全部制动分支。速度v1的1532/1534和v2的1533/1535均原生0，失败保留，15秒就绪及控制时序门槛未改。这是模块启动诊断，不是硬件或端到端实时验收。</p><p><a href="control_startup_comparison.json">启动依赖测量</a></p></section>'
    if (out/'speed_comparison.json').exists():
        comparison=read(out/'speed_comparison.json')
        cells=[]
        for label,item in [('调整前',comparison['baseline']),('调整后',comparison['candidate'])]:
            for stage,metrics in item['stages'].items():
                values=[label,stage,round(metrics['duration_s'],2),round(metrics['actual_path_m'],3),
                    round(metrics['actual_phase_mean_m_s'],3),round(metrics['forward_command_s'],2),
                    round(metrics['pivot_command_s'],2),round(metrics['stop_command_s'],2)]
                cells.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in values)+'</tr>')
        intro+='<section class="card"><h2>同初态速度与阶段耗时对照</h2><p>以下位移来自运行结束后的物理轨迹评价，未输入策略。不同速度可改变观察和路线，不能将不同路线总时长差全部归为车速。此前全套定位修复继承，本轮不改定位门槛。</p><div style="overflow:auto"><table><tr><th>版本</th><th>阶段</th><th>秒</th><th>实际路程米</th><th>阶段均速</th><th>前进秒</th><th>原地转向秒</th><th>停车秒</th></tr>'+''.join(cells)+'</table></div><p><a href="speed_comparison.json">完整速度对照</a></p></section>'
    if (out/'startup_validation.json').exists():
        startup=read(out/'startup_validation.json')
        intro+='<section class="card"><h2>原生启动验证与完整任务分开计分</h2><p>实际完成环视并进入阶段二：'+str(startup['startup_completed'])+'/'+str(startup['completed'])+'；完整任务严格通过：'+str(startup['strict'])+'/'+str(startup['completed'])+'；发生物理碰撞：'+str(startup['collisions'])+'例。定位恢复和工程回放通过不代表完整导航或碰撞安全通过。</p><p><a href="startup_validation.json">逐例启动时刻、跟踪、偏航误差与碰撞对象</a></p></section>'
    if (out/'startup_validation.json').exists():
        detail=read(out/'startup_validation.json')
        performance=[]
        for item in detail['cases']:
            values=[item['case'],item.get('stage2_first_tracking_loss_s'),item.get('controlled_navigation_pivot_frames',0),
                item.get('adaptive_depth_frames',0),round(item.get('computation_p95_s',0),3),round(item.get('computation_max_s',0),3)]
            performance.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in values)+'</tr>')
        intro+='<section class="card"><h2>定位模式与墙钟耗时</h2><p>此处是实际同步运行耗时，包含规划；推理和规划时物理暂停。即使全部工程检查通过，也不等于真实机器人实时运行通过。受控转向帧只约束平移自由度，转角仍须实测配准。</p><div style="overflow:auto"><table><tr><th>用例</th><th>阶段二首次失跟秒</th><th>导航受控转向帧</th><th>深度加密帧</th><th>计算P95秒</th><th>单次计算最大秒</th></tr>'+''.join(performance)+'</table></div></section>'
    if (out/'startup_validation.json').exists():
        acquisition=[]
        for item in read(out/'startup_validation.json')['cases']:
            values=[item['case'],item.get('first_target_detection_s'),item.get('target_detection_calls'),item.get('first_metric_goal_s'),item.get('first_target_anchor_s'),item.get('first_fast_command_s')]
            acquisition.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in values)+'</tr>')
        intro+='<section class="card"><h2>目标识别与三维目标建立</h2><p>SAM检出、初步三维候选、目标锚定和首次加速分别统计；初步候选不代表目标几何已锚定。None表示本轮没有获得；保持原模型、提示词和0.45门槛，不把工作台识别当成案板识别。</p><div style="overflow:auto"><table><tr><th>用例</th><th>首次目标检测秒</th><th>有目标检测的调用数</th><th>首次三维候选秒</th><th>首次目标锚定秒</th><th>首次快走指令秒</th></tr>'+''.join(acquisition)+'</table></div></section>'
    for name in plan['cases']:
        diagnostic=out/'runs'/name/'native'/name/'source_endpoint_diagnostic_eval_only.json'
        if diagnostic.exists():
            source=read(diagnostic);e=source['evaluation']
            intro+=f'<section class="card"><h2>{name}：源工作区终点诊断</h2><p>120秒时仍在案板精调，源工作区未确认，洗手架段未开始。按最后已保存物理状态事后核算：案板侧实体前缘间距{e["GT_nearest_body_front_gap_m"]*100:.2f}厘米，切向偏差{e["GT_lateral_error_m"]*100:.2f}厘米，偏航{e["GT_yaw_error_rad"]*180/3.141592653589793:.2f}度；未满足原7.5～18厘米、8厘米、3度条件。此诊断没有改写正式评分，也没有向控制器提供真值；最终制动后可能有微小位移。</p></section>'
    if (out/'tracking_diagnostics.json').exists():
        diagnostics=read(out/'tracking_diagnostics.json')['cases'];lines=[]
        for d in diagnostics:
            trace=d.get('frozen_zero_seed_trace',{});ratio=trace.get('valid_fraction')
            values=[d['case'],d['first_invalid_time_s'],d.get('first_invalid_valid_depth_points'),d.get('first_invalid_RGBD_features'),
                f'{ratio*100:.2f}%' if ratio is not None else '未建立初始参考',
                '有原判据合格解' if d.get('offline_alternative_seed_has_original_threshold_fit') else '未做旋转参考反事实']
            lines.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in values)+'</tr>')
        intro+='<section class="card"><h2>主要失败原因：环视定位参考未能保持</h2><p>01、02、03、09在环视中首次失配；原深度旋转配准固定以零转角开始，第一轮合格匹配比例分别约16.90%、19.19%、23.05%、24.91%，低于原25%门槛，随后参考超时且未恢复。12从第一帧就缺少RGB-D特征，未建立初始参考。现场仍有大量有效深度点，不能把这些拒绝简单归为点云总量太少。</p><p>对上述4对原始相邻观测做离线重算，在不改原配准门槛的条件下，正向初值可得到合格拟合；这只是定位前端的修复线索，没有合入冻结导航，也不是新导航通过。下一步可验证有限多初值旋转配准与初始弱纹理视角的观测恢复。当前没有进入阶段二，不能据本轮判定路径规划或末端停靠已有效；两个转移任务均未完成源工作区准备。</p><div style="overflow:auto"><table style="border-spacing:10px"><thead><tr><th>用例</th><th>首次失配秒</th><th>当帧有效深度点</th><th>RGB-D特征</th><th>零初值匹配比例</th><th>离线反事实</th></tr></thead><tbody>'+''.join(lines)+'</tbody></table></div><p><a href="tracking_diagnostics.json">逐帧诊断与原函数追踪</a> · <a href="audits/audit_summary.json">来源与完整制动回放</a></p><p>定位失效后地图不再更新。显示时间使用实际保存帧的观测时刻，同时保留地图证据的旧时间；单帧候选点显示为机体坐标，未伪装成已融合地图。</p></section>'
    if plan.get('initialization_failure_evidence'):
        intro+='<section class="card"><h2>入口接入修复记录</h2><p>首轮场景软链接使USD相对资源路径解析错误，发生于导航开始前，导航帧数0；原失败保留。当前轮采用绝对子图层包装入口，5个实际入口均重新组成检查通过，机器人、家具、灯光、初态、策略和评分保持；没有通过重抽起点或重跑已失败导航改变结果。</p><p><a href="'+html.escape(os.path.relpath(Path(plan['initialization_failure_evidence'])/'index.html',out))+'">首轮初始化失败记录</a> · <a href="prepared_input_composition_validation.json">实际输入路径组成核验</a></p></section>'
    if not datasets:
        status='严格工程门未通过，未启动导航。' if not gate.get('all_checks_passed') else '尚无可展示的导航视频；初始化和执行日志已保留。'
        document='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>新教室阶段二速度调整报告</title><style>body{max-width:1200px;margin:24px auto;padding:16px;font:15px/1.7 system-ui;background:#f0f4f7;color:#183344}.card{background:white;border-radius:12px;padding:20px}td,th{padding:8px}a{color:#226987}</style><h1>新教室阶段二速度调整报告</h1><p>'+status+'</p>'+intro+'</html>'
    else:
        t=template_for_single_map().replace('点云显示抽样不影响规划。','点云显示抽样不影响全像素规划。')
        t=camera_template(enhance(ray_template(t)))
        t=t.replace('深度 V2 · 完整高度单图闭环','新教室 · 阶段二速度调整验证')
        t=t.replace('完整高度单图 · 两个旧失败案例复测','新教室地图 · 速度调整验证与同步点云')
        t=t.replace('DEPTH V2 / FULL HEIGHT / TWO NATIVE REGRESSIONS','SCANNED KITCHEN / TRANSIT SPEED V1 / LIVE BRAKING')
        t=t.replace('本轮两次新Isaac仿真','本轮新教室实际执行')
        t=t.replace('rgbd-v2-full-height-single-map-dev-v1',plan['revision'])
        t=re.sub(r'<p class="footer">.*?</p>',
            '<p class="footer">本轮独立修复候选rgbd-v2-transit-speed-dev-v4，默认发布仍为rgbd-v2final，场景scanned_kitchen_v1；本轮计划执行一例，导出本报告不增加导航运行或改变评分。雷达v8final保持。视频、SAM、点云与地图均已嵌入，建议使用桌面版Chrome／Edge离线打开。</p>',t,count=1,flags=re.S)
        t=t.replace('绿色：完整高度已证自由','绿色：实测射线穿过且无在期障碍终点')
        t=t.replace("group==='all'||m.name.startsWith(group)","group==='all'||m.group===group")
        t=t.replace('<option value="door_cold_start">门口05</option><option value="station_transfer_continuous_session">连续转移01</option>',
            ''.join('<option value="'+group+'">'+label+'</option>' for group,label in [('cold','随机起步'),('transfer','连续转移')] if any(m['group']==group for m in manifest)))
        t=t.replace('<section class="card"><div class="toolbar"><label>分组 ',intro+'<section class="card"><div class="toolbar"><label>分组 ')
        t=t.replace('task.object_center_xyz,task.docking_pose_se2,task.planning_waypoint_se2','task.object_center_xyz,task.docking_pose_se2,task.staging_pose_se2,task.planning_waypoint_se2')
        t=t.replace("[task.planning_waypoint_se2,'W 子目标',","[task.staging_pose_se2,'S 预停靠','#f06c9b'],[task.planning_waypoint_se2,'W 子目标',")
        t=t.replace("(s.strict?'通过':'未通过')","(s.strict==null?'未评分':s.strict?'通过':'未通过')").replace("(s.practical?'通过':'未通过')","(s.practical==null?'未评分':s.practical?'通过':'未通过')")
        t=t.replace("+(snapshot.uninitialized_map_evidence?' · 地图尚未初始化':'')",
            "+(snapshot.uninitialized_map_evidence?' · 地图尚未初始化':snapshot.map_evidence_time_s!=null&&snapshot.map_evidence_time_s<snapshot.time_s-1e-7?' · 地图证据停留于 '+snapshot.map_evidence_time_s.toFixed(1)+' s（定位丢失后未更新）':'')")
        t=t.replace('</main>','<section class="card"><h2>实际控制时间线</h2><canvas id="motionTimeline" style="height:130px"></canvas><pre id="transitState"></pre><p>绿：前进，橙：旋转，灰：零速度。点击可同步视频、点云及规划图。</p></section></main>')
        t=t.replace('</body>',TIMELINE+'</body>')
        before,after=t.split('__PAYLOADS__')
        payloads=[]
        for i,(data,movie) in enumerate(datasets):
            packed=gzip.compress(json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode(),mtime=0)
            payloads.append(f'<script type="application/octet-stream" id="payload-{i}">'+base64.b64encode(packed).decode()+'</script>\n')
            payloads.append(f'<script type="application/octet-stream" id="video-{i}">'+movie+'</script>\n')
        document=before+''.join(payloads)+after.replace('__MANIFEST__',json.dumps(manifest,ensure_ascii=False))
    target=out/'index.html';temporary=out/'index.partial.html';temporary.write_text(document);temporary.replace(target)
    write(out/'embedded_report_receipt.json',dict(output=str(target),sha256=sha(target),bytes=target.stat().st_size,
        data_cases=len(datasets),planned_cases=len(plan['cases']),sources=receipts,external_media_required=False,old_template_reused=True,
        report_generation_starts_no_navigation=True,projection_adapter_source=str(Path(sys.modules['femto_dev.navigation'].__file__))))
    print(json.dumps(dict(report=str(target),complete_results=summary['completed_results'],video_cases=len(datasets))),flush=True)


if __name__=='__main__':main()
