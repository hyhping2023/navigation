"""Export new-map runs using the existing embedded video/cloud/map template."""
import argparse
import base64
import gzip
import hashlib
import html
import json
import os
import re
import time
from pathlib import Path
import sys
import numpy as np

ROOT=Path('/data2/share/huangyehua/navigation')
sys.dont_write_bytecode=True
FROZEN=Path('/data2/share/huangyehua/navigation/depth_method/candidates/rgbd-v4-target-centered-v17/source')
sys.path[:0]=[str(FROZEN/'depth_method'),str(FROZEN/'our_method')]
# Projection and filtering must come from the selected release.
from femto_dev.navigation import NativeAdapter
sys.path.insert(0,str(ROOT/'depth_method/scripts'))
from report_depth_v2_full_height import case_data,template_for_single_map
from report_depth_v2_staged_approach import camera_template,ray_template,TIMELINE
from add_ray_obstacle_overlay import label_cloud,enhance
from fix_cloud_view_orientation import embed_camera
from report_depth_v2_continuous_transit import motion_metrics
from report_depth_v2_task_navigation import png


def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve();plan=read(out/'experiment_plan.json')
    registration=read(out/'runs'/plan['cases'][0]/'current_scene_selection.json')
    cases_path=ROOT/registration['cases']
    assert sha(cases_path)==registration['map_and_suite_sha256'][registration['cases']]
    inputs=read(cases_path)
    assert inputs['revision']==registration['selected_suite']==plan['evaluation_suite']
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
                staging=row.get('v3',{}).get('staging_pose')
                region=(row.get('v4',{}).get('formal_staging_region') or row.get('v4',{}).get('staging_region'))
                if region is not None and region.get('center') is not None:
                    staging=[*region['center'][:2],region['yaw']]
                snapshot['v3']=row.get('v3',{})
                snapshot['v4']=row.get('v4',{})
                snapshot['task']=dict(object_center_xyz=row.get('measured_target',{}).get('center'),image_center=row.get('v4',{}).get('live_target'),measured_workarea_gap=row.get('v4',{}).get('range'),arrival=row.get('v4',{}).get('arrival'),staging_pose_se2=row.get('v3',{}).get('staging_pose'))
                with np.load(folder/'maps'/f'{snapshot["sequence"]:06d}.npz',allow_pickle=False) as saved:
                    for mode,fkey,hkey in [('local','v4_local_free','v4_local_occupied'),('longterm','v4_longterm_free','v4_longterm_occupied')]:
                        if fkey in saved:
                            state=np.where(saved[hkey],2,np.where(saved[fkey],1,0))
                            palette=np.array([[222,227,233],[106,211,171],[229,91,91]],np.uint8)
                            snapshot['v4_'+mode+'_layer']=png(palette[state].transpose(1,0,2)[::-1])
                    allowed=saved['v3_circle_center_free']
                    overlay=np.zeros((*allowed.shape,4),dtype=np.uint8)
                    overlay[allowed]=[30,111,232,110]
                    snapshot['v3_center_layer']=png(overlay.transpose(1,0,2)[::-1])
                    snapshot['v3_center_cells']=int(allowed.sum())
                if staging is not None and snapshot.get('task'):
                    snapshot['task']['staging_pose_se2']=staging
                waypoint=row.get('v4',{}).get('observation_waypoint')
                if waypoint:snapshot['task']['viewpoint_pose_se2']=[*waypoint['center'],waypoint['yaw']]
                committed=row.get('v3',{}).get('entry_path')
                if committed and row['v3']['phase'] in ('entry','docked') and snapshot.get('task'):
                    # Show the actual committed endpoint, not the inherited
                    # fixed 12 cm reference still exported as measured_goal.
                    snapshot['task']['measured_reference_pose_se2']=snapshot['task'].get('docking_pose_se2')
                    snapshot['task']['docking_pose_se2']=committed[-1]
                    snapshot['task']['front_standoff_m']=row['v3'].get('selected_standoff_m',.20)
                    snapshot['task']['display_goal_source']='recorded_committed_entry_endpoint'
            receipt['display_snapshot_clock_alignment']=timing_fixes
            data['transit_trace']=[dict(time_s=r['observation_time_s'],stage=r['stage'],status=r['status'],
                map_update={k:r['map'].get(k) for k in ['geometry_epoch','dirty_tiles','active_pending_tiles','active_update_pending','corrected_sources_this_frame','mapping_wall_s']},
                applied=r['receiver_applied_vw'],requested=r['command_vw'],checker_reason=r.get('checker_reason'),
                task=r.get('task_navigation'),goal_category=r.get('goal_category'),leg=r.get('leg'),
                transit=r.get('v3'),staged=r.get('v3'),localization=r.get('slam',{}).get('v3_motion_commit'),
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
            source_strict_success=bool(result and result.get('leg_results') and result['leg_results'][0]['evaluation']['strict_success']),
            source_practical_success=bool(result and result.get('leg_results') and result['leg_results'][0]['evaluation']['practical_success']),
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
    summary=dict(scene='scanned_kitchen_v1',evaluation_suite=plan['evaluation_suite'],policy=plan['revision'],planned=len(plan['cases']),
        completed_results=sum(r['complete_result'] for r in results),strict=sum(r['strict'] is True for r in results),
        practical=sum(r['practical'] is True for r in results),collisions=sum(r['contacts'] or 0 for r in results),
        unscored=sum(not r['complete_result'] for r in results),semantic_calls=sum(r['semantic_calls'] for r in results),
        stage2_cases=sum(r['stage2'] for r in results),stage3_cases=sum(r['stage3'] for r in results),
        synchronous_checks_passed=gate.get('synchronous_checks_passed',False),applicable_checks_passed=gate.get('applicable_passed'),applicable_checks_total=gate.get('applicable_total'),all_engineering_checks_passed=gate.get('all_checks_passed',False),engineering_total=gate.get('total'),
        engineering_passed=gate.get('passed'),all_safety_replays_passed=bool(results) and all(r['complete_result'] and r['lease_replay'].get('passed') is True for r in results),
        automatic_retries=0,real_time_accepted=False,hardware_accepted=False,old_scores_rewritten=False,cases=results)
    if (out/'source_stop_diagnosis.json').exists():
        source_diagnosis=read(out/'source_stop_diagnosis.json')
        for row in results:
            row['source_completed_by_controller']=source_diagnosis['source_controller_completed']
            row['source_strict_success']=source_diagnosis['source_strict_success']
            row['source_practical_success']=source_diagnosis['source_practical_success']
        summary['source_strict_success']=source_diagnosis['source_strict_success']
        summary['source_practical_success']=source_diagnosis['source_practical_success']
    write(out/'navigation_summary.json',summary)
    validation=read(out/'v4_execution_validation.json')
    startup=read(out/'startup_validation.json')
    new_scores=read(out/'v4_task_scores.json')
    summary['v4_successes']=new_scores['successes']
    summary['v4_protocol']=new_scores['scoring_protocol']
    summary['v4_results']=new_scores['cases']
    write(out/'navigation_summary.json',summary)
    intro='<section class="card"><h2>深度V4：工作区区域保持与前缘对正</h2><p>阶段一环视更新语义地图；阶段二沿外接圆二维路线进入目标工作区域前方，选择横向位置和近似正对姿态；阶段三依据关联工作区前缘、当前深度和目标主体图像位置执行短距离接近。目标区域与接近侧保持，当前测量独立更新。</p><p>新合同：相对工作区前缘法线偏航≤5°，目标主体水平中心误差≤5%，实体间距15～30厘米、期望20厘米；停稳0.5秒且至少两份新鲜RGB-D。原严格／实用评分保留。机械臂工作空间与实际操作未验收。</p></section>'
    intro+='<section class="card"><h3>本轮实际结果</h3><p>新V4合同通过 '+str(new_scores['successes'])+'/'+str(summary['completed_results'])+'；原严格 '+str(summary['strict'])+'/'+str(summary['completed_results'])+'，原实用 '+str(summary['practical'])+'/'+str(summary['completed_results'])+'，接触例数 '+str(summary['collisions'])+'。每例按原初态执行一次，单目标120秒、连续转移240秒。</p><div style="overflow:auto"><table><tr><th>case</th><th>任务</th><th>终态</th><th>原严格</th><th>原实用</th><th>接触</th><th>仿真秒</th><th>帧</th><th>SAM</th></tr>'+''.join(rows)+'</table></div></section>'
    intro+='<section class="card"><h3>新合同的独立评价</h3><p>下列中心位置由原始RGB中的目标主体／工作区域独立审阅得到，距离由实体车体矩形和目标工作区边界计算；均只用于评价，未输入导航。</p>'
    for item in new_scores['cases']:
        intro+='<details open><summary>'+html.escape(item['case'])+' · '+('通过' if item['success'] else '未通过')+'</summary><pre>'+html.escape(json.dumps(item,ensure_ascii=False,indent=2))+'</pre></details>'
    intro+='</section>'
    intro+='<section class="card"><h3>工程、来源与实际分支</h3><p>完整工程 '+str(gate['passed'])+'/'+str(gate['total'])+'，同步适用 '+str(gate['applicable_passed'])+'/'+str(gate['applicable_total'])+'。'+str(plan['source_files'])+'份冻结运行来源，'+str(plan['new_tests'])+'项新增回归。原高度区间、射线障碍规则、4厘米余量和全部原生提前制动保持。</p><p>'+html.escape(validation['summary_zh'])+'</p><p><a href="engineering/engineering_gate.json">完整工程门</a> · <a href="audits/audit_summary.json">实际来源与全部运动制动回放</a> · <a href="v4_execution_validation.json">V4实际分支核验</a></p></section>'
    intro+='<section class="card"><h3>当前修订的实际接线</h3><p>关联工作区前缘提供姿态参考；案板的窄柄和挂绳从主体中心计算中排除。区域与当前测量分离，裁切不会重置区域。新鲜障碍立即否决，旧障碍只有经原命中高度和像素范围的多次独立穿过观测才能清除；时间衰减不产生自由空间。</p><p>IMU原始角速度与关节编码器由仿真传感器读取，不向策略导出世界位姿、绝对方向或世界速度。融合后的运动再次复核真实深度，失去视觉定位仍停车。源坐标、时间和所有制动检查保留。</p></section>'
    intro+='<section class="card"><h3>组件与前置失败记录</h3><p>存档RGB-D前缘回放只验证观测处理，没有执行新版未来运动。部分帧存在方向离群，本版拒绝单次超过3°的方向更新；完整任务以本轮原生结果独立评价。首轮2138/2139失败及队列唤醒修复保留；随后新增惯性恢复与编码器跨界检查，并重新执行完整工程门。</p><p><a href="../kitchen20_v4_operable_20261112_v4/edge_component_replay.json">前缘组件回放</a> · <a href="../kitchen20_v4_operable_20261112_v4/pre_native_fusion_guard/scope.json">原生前失败与修复</a></p></section>'
    intro+='<section class="card"><h3>物理与传感器时钟</h3><p>历史第四修订两次初始化在第二帧被非因果IMU时间拒绝，各仅一帧、无非零指令、无完整导航成绩。本版配置全部物理场景为120Hz，逐物理步核验实际时间增量，在静止期拟合原始IMU时钟与物理时钟的映射，并保留原始传感器时间。该接线变化不代表硬件标定通过。</p><p><a href="../kitchen20_v4_operable_20261112_v4/index.html">原接线失败记录</a> · <a href="v4_execution_validation.json">本轮实际时钟及传感器核验</a></p></section>'
    intro+='<section class="card"><h3>唯一物理场景会话修复</h3><p>第五修订实际时间增量检查仍拒绝，两次均没有观测帧。原USD有主场景和冰箱资产自带场景；本版仅在会话层停用同重力且无子几何的重复场景，246个刚体／碰撞体显式归属主场景。11624项非场景属性前后一致、所有源图层不变。旧运行保留，跨时钟版本不作为受控速度对照。</p><p><a href="physics_owner_offline_audit.json">原场景属性一致性核验</a> · <a href="../kitchen20_v4_operable_20261112_v5/index.html">第五修订启动拒绝记录</a></p></section>'
    intro+='<section class="card"><h3>交接位与目标视野冲突修复</h3><p>第六修订03在61.0秒停止：地图与原生制动可行，但短横移所需的转向被目标视野规则中断，可行交接位被拉黑。本版允许已锁定区域的通行暂时离开目标视野，到达圆形交接位后再按同关键帧绑定的前缘方向原地对准，并等待停稳后的新身份观测。阶段三使用既有地图前缘参考和当前测距，不反复要求完整前缘重拟合；旧参考时间保留，当前深度、整车碰撞与全部制动仍必过。</p><p><a href="../kitchen20_v4_operable_20261112_v6/staging_view_conflict_diagnosis.json">原生冲突证据</a> · <a href="../kitchen20_v4_operable_20261112_v6/index.html">第六修订完整结果</a></p></section>'
    intro+='<section class="card"><h3>最终视角与固定短进场</h3><p>本版按最终前缘朝向和相机安装位姿求横向交接位置，交接位前缘间距先取40厘米；停稳后需要一份新的完整水平中心，竖直裁切仍允许。已可信的前缘不再重复拟合，只随同关键帧修正。进场前检查实际短线终点的图像中心，进场中保持已提交航向；偏出5°窗口仍停车。路线小偏差先制动并从当前位置重连，不把通过碰撞检查的终点误列为障碍。原独立评分及全部安全门保持。</p><p><a href="../kitchen20_v4_operable_20261112_v7/entry_center_heading_diagnosis.json">上一修订的实际中心／朝向冲突</a> · <a href="../kitchen20_v4_operable_20261112_v7/index.html">上一修订完整结果</a></p></section>'
    intro+='<section class="card"><h3>主动刹停与局部参考保持</h3><p>进入原到达窗口后先主动请求零速度，实测停稳后才计0.5秒确认。中心超出5%时禁止继续微速前进；只有转后仍同时满足原5°前缘和5%中心窗口且全部原生制动通过，才允许先停车作小角度修正。</p><p>进场绑定交接位停稳时的一次新水平中心，不再因近场SAM裁切而反复重锁。原语义时间保留，最多24秒／0.35米的局部参考只随真实定位重锚；当前深度每帧关联核验，定位缺失或证据不符仍停车。新SAM结果仍保存，未假装刷新旧来源。身份时效合同改变单列，独立图像／几何评分未变。</p><p><a href="../kitchen20_v4_operable_20261113_v9/pre_native_identity_guard/scope.json">原生前合同修订及原72项检查记录</a></p></section>'
    intro+='<section class="card"><h3>继承 v16 的进场联合朝向</h3><p>继承：若按当前朝向直走会超出原5%终点图像窗口，先找同时满足原前缘朝向和当前／终点窗口的朝向，再按原运动准入做小幅原地转向；无法通过仍停车，不在已到位的阶段二、三之间空循环。<a href="archived_entry_heading_replay.json">原失败帧的几何候选回放</a>。继承：一次停稳完整观测后保持目标瞄准参考；原语义来源24秒／机器人位移24厘米内，最终交接须有两份间隔至少0.2秒的当前深度关联支撑，无需再次SAM重锁。过期、引用变化或深度支撑失败回到原观察流程；交接后原阶段三24秒／35厘米预算从实际交接开始，语义来源时间保持。<a href="archived_completed_view_handover_replay.json">真实帧交接状态机回放</a> · <a href="archived_completed_view_support_probe.json">原始深度支撑核验</a>。继承：补看目标在路线重连和观察距离扩展时保持；拉远只沿工作区外法线增加最多原定50厘米观察距离，不返回旧横向位置，不刷新原语义来源。取得完整停稳新中心后才恢复最终接近位规划。<a href="archived_pending_view_replay.json">原失败点的保存地图组件回放</a>。继承修复：没有三维目标时，每段最多0.6米的方向观察路线改以当前位置为中心，原检测来源、时间及多视角一致性保持。完整SE2的零初值配准失败后，增加真实IMU／轮编码器初始化的候选，仍要求原秩、残差、双向循环及跨密度共识；转向后前进先验证完整SE2能力，失败使用原有界补看预算，不拉黑仍可通行的目的地。下一目标接续先按实走轨迹返回原选定的宽裕观察位，再作最多24秒的局部环视；环视只用当前已知可旋转空间，目标或可行方向路线出现即结束，不重启SLAM、不更新起点证书。本修订还在同实例目标右侧或左侧裁切时，按标定相机和工作区切向选择累计不超过24厘米的横向观察位，先通过原外接圆路线与全部原生制动；取得停稳后的完整新中心后重新计算交接位，再交给阶段三。它不重锁工作区、不据裁切估算目标中心、不放宽到达评分。地图、车体、安全余量、速度、任务预算及评分保持。</p><p><a href="archived_failure_replay.json">原失败帧的实际前端组件回放</a> · <a href="../kitchen20_v4_operable_20261113_v10_stability/index.html">上一版三次冻结运行</a></p></section>'
    if (out/'staging_plan_audit.json').exists():
        staging=read(out/'staging_plan_audit.json')
        lines=[]
        for item in [*staging['previous'],staging['current']]:
            sink=next((leg for leg in item['legs'] if leg['category']=='sink'),{})
            lines.append('<tr><td>'+html.escape(item['report'])+'</td><td>'+str(item['sim_seconds'])+'</td><td>'+str(sink.get('route_goal_count',0))+'</td><td>'+str(sink.get('lateral_moves',0))+'</td><td>'+str(sink.get('separate_outward_moves',0))+'</td></tr>')
        intro+='<section class="card"><h3>v17：固定正式预停靠点，补看位单独管理</h3><p>普通路线重连只修路线，保持正式终点；实测地图阻挡或完整新观测证明进场窗口不合适时，记录原因后重选。初选用完整掩码和深度尺度预测视野；预测只排序，实际交接仍需原停稳观测和当前深度。补看侧移与50厘米内的后移合并认证，原评分和安全门保持。图中粉色S为正式预停靠点，橙色O为临时补看位。</p><table><tr><th>运行</th><th>仿真秒</th><th>洗手台路线目标数（含补看）</th><th>侧向补看次数</th><th>单独外移次数</th></tr>'+''.join(lines)+'</table><p>这是实际路线和观测的对照，不作受控墙钟提速声明。<a href="staging_plan_audit.json">逐次选点、释放原因及重连核验</a></p></section>'
    intro+='<section class="card"><h3>实际分支与验证范围</h3><p>本轮只统计本轮保存的状态、传感器和动作；新增配准、方向续接及转向到前进检查是否实际触发，请查下方逐项统计。组件回放不算新的原生导航。</p><p><a href="actual_branch_coverage.json">本轮实际分支</a></p></section>'
    if (out/'computation_breakdown.json').exists():
        costs=read(out/'computation_breakdown.json')['timings']
        intro+='<section class="card"><h3>实际计算耗时</h3><p>平均建图 '+str(round(costs['mapping_s']['mean_s'],3))+' 秒，定位 '+str(round(costs['localization_s']['mean_s'],3))+' 秒，规划与控制 '+str(round(costs['planning_and_control_s']['mean_s'],3))+' 秒；整帧计算P95 '+str(round(costs['total_s']['p95_s'],3))+' 秒。同步仿真在计算时暂停物理，尚不满足实时部署；本轮成功不表示实时通过。</p><p><a href="computation_breakdown.json">原始耗时统计</a></p></section>'
    for item in startup['cases']:
        intro+='<section class="card"><h3>'+html.escape(item['case'])+' 定位与同步耗时</h3><p>最大位置误差 '+str(round(item['max_position_error_m_evaluation_only']*100,2))+' 厘米；失跟 '+str(item['total_tracking_loss_frames'])+' 帧；计算P95 '+str(round(item['computation_p95_s'],3))+' 秒、最大 '+str(round(item['computation_max_s'],3))+' 秒。计算暂停物理，本轮不作为实时或硬件验收。</p></section>'
    intro+='<section class="card"><p><a href="../kitchen20_v3_rewrite_20261112_v33/index.html">V3 v33原失败报告</a>。新旧任务成功标准不同，不能把通过数差直接解释为同标准成功率提升。原地图及默认发布rgbd-v2final／雷达v8final保持。</p></section>'
    if (out/'review_summary_fragment.html').exists():
        intro=(out/'review_summary_fragment.html').read_text()+intro
    if not datasets:
        status='同步导航适用检查未通过，未启动导航。' if not gate.get('synchronous_checks_passed') else '尚无可展示的导航视频；初始化和执行日志已保留。'
        document='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>深度V4 · 区域保持与前缘对正报告</title><style>body{max-width:1200px;margin:24px auto;padding:16px;font:15px/1.7 system-ui;background:#f0f4f7;color:#183344}.card{background:white;border-radius:12px;padding:20px}td,th{padding:8px}a{color:#226987}</style><h1>深度V4 · 区域保持与前缘对正报告</h1><p>'+status+'</p>'+intro+'</html>'
    else:
        t=template_for_single_map().replace('点云显示抽样不影响规划。','点云显示抽样不影响全像素规划。')
        t=camera_template(enhance(ray_template(t)))
        t=t.replace('深度 V2 · 完整高度单图闭环','深度V4 · 区域保持与前缘对正')
        t=t.replace('完整高度单图 · 两个旧失败案例复测','深度V4 · 实际视频与射线地图')
        t=t.replace('DEPTH V2 / FULL HEIGHT / TWO NATIVE REGRESSIONS','RGBD V4 / WORK AREA / FRONT ALIGNED')
        t=t.replace('本轮两次新Isaac仿真','本轮新教室实际执行')
        t=t.replace('rgbd-v2-full-height-single-map-dev-v1',plan['revision'])
        t=re.sub(r'<p class="footer">.*?</p>',
            '<p class="footer">本轮新一代候选rgbd-v4-target-centered-dev-v17，默认发布仍为rgbd-v2final，场景scanned_kitchen_v1；本轮计划执行'+str(len(plan['cases']))+'例，导出本报告不增加导航运行或改变评分。雷达v8final保持。视频、SAM、点云与地图均已嵌入，建议使用桌面版Chrome／Edge离线打开。</p>',t,count=1,flags=re.S)
        t=t.replace('<video id="video" controls preload="metadata"></video>', '<div style="position:relative"><video id="video" controls preload="metadata"></video><div style="position:absolute;left:45%;top:0;width:10%;height:85%;border-left:1px dashed #61efbe;border-right:1px dashed #61efbe;pointer-events:none"></div><div style="position:absolute;left:50%;top:0;height:85%;border-left:1px solid #61efbe;pointer-events:none"></div></div>')
        t=t.replace('绿色：完整高度已证自由','绿色：实测射线穿过且无在期障碍终点')
        t=t.replace("group==='all'||m.name.startsWith(group)","group==='all'||m.group===group")
        t=t.replace('<option value="door_cold_start">门口05</option><option value="station_transfer_continuous_session">连续转移01</option>',
            ''.join('<option value="'+group+'">'+label+'</option>' for group,label in [('cold','随机起步'),('transfer','连续转移')] if any(m['group']==group for m in manifest)))
        t=t.replace('<section class="card"><div class="toolbar"><label>分组 ',intro+'<section class="card"><div class="toolbar"><label>分组 ')
        t=t.replace('task.object_center_xyz,task.docking_pose_se2,task.planning_waypoint_se2','task.object_center_xyz,task.docking_pose_se2,task.staging_pose_se2,task.viewpoint_pose_se2,task.planning_waypoint_se2')
        t=t.replace('...trace.map(r=>r.pose),','...trace.map(r=>r.pose),...(snapshot.v3?.transit_path||[]),...(snapshot.v3?.entry_path||[]),')
        t=t.replace('<canvas id="base" style="height:530px"></canvas>', '<div class="toolbar"><label><input id="v3Centers" type="checkbox"> 显示圆形中心可通行格（蓝色）</label><label><input id="v3Circle" type="checkbox" checked> 显示43.78厘米外接圆</label></div><canvas id="base" style="height:530px"></canvas><p>绿：原始射线自由图；蓝色覆盖：圆形中心可通行格。青色虚线：实际通行规划；紫色实线：局部进场参考及实际轨迹；粉色S：正式预停靠位；橙色O：临时补看位。目标身份保持，实时图像位置与距离单独更新。没有实际生成的路径不补画。</p>')
        lock_marker=""" const lockedGoal=snapshot.v3?.approach_reference?.active?snapshot.v3.approach_reference.current_goal:null;
 if(lockedGoal){ctx.beginPath();ctx.arc(px(lockedGoal),py(lockedGoal),6,0,2*Math.PI);ctx.strokeStyle='#9d2aa2';ctx.lineWidth=3;ctx.stroke();ctx.fillStyle='#9d2aa2';ctx.fillText('L 锁定停靠参考',px(lockedGoal)+9,py(lockedGoal)+16)}
 function line(path,color,dash=[])"""
        t=t.replace(' function line(path,color,dash=[])',lock_marker,1)
        marker=' function line(path,color,dash=[])'
        assert marker in t
        t=t.replace(marker,""" if($('v3Centers').checked&&snapshot.v3_center_layer){if(!snapshot._v3Image){snapshot._v3Image=new Image();snapshot._v3Image.onload=()=>drawMaps();snapshot._v3Image.src=snapshot.v3_center_layer}const im=snapshot._v3Image;if(im.complete&&im.naturalWidth)ctx.drawImage(im,px(snapshot.origin),py([0,snapshot.origin[1]+extent]),extent*scale,extent*scale)}
 function line(path,color,dash=[])""")
        t=t.replace("line(snapshot.route?.path,'#009bd0',[5,4]);", "line(snapshot.route?.path,'#009bd0',[5,4]);line(snapshot.v3?.transit_path,'#009bd0',[5,4]);line(snapshot.v3?.entry_reference_path,'#a346cf',[4,4]);line(snapshot.v3?.actual_entry_trace,'#007a9b');if($('v3Circle').checked&&snapshot.v3?.circle_radius_m){ctx.beginPath();ctx.arc(px(q),py(q),snapshot.v3.circle_radius_m*scale,0,Math.PI*2);ctx.strokeStyle='#eb8a16';ctx.lineWidth=2;ctx.setLineDash([6,4]);ctx.stroke();ctx.setLineDash([])}")
        t=t.replace('</body>',"<script>for(const id of ['v3Centers','v3Circle'])document.getElementById(id).addEventListener('change',()=>drawMaps());</script></body>")
        t=t.replace('<canvas id="base" style="height:530px"></canvas>', '<label>地图 <select id="v4MapMode"><option value="fused">当前决策合成图</option><option value="local">近期观测图</option><option value="longterm">长期图（独立观测确认）</option></select></label><canvas id="base" style="height:530px"></canvas>')
        old_draw='if(images[k]?.complete&&images[k].naturalWidth)ctx.drawImage(images[k],px(snapshot.origin),py([0,snapshot.origin[1]+extent]),extent*scale,extent*scale);'
        new_draw="let background=images[k];const mode=document.getElementById('v4MapMode')?.value||'fused';const src=snapshot['v4_'+mode+'_layer'];if(mode!=='fused'&&src){snapshot._temporalImages??={};if(!snapshot._temporalImages[mode]){const im=new Image();im.onload=()=>drawMaps();im.src=src;snapshot._temporalImages[mode]=im}background=snapshot._temporalImages[mode]}if(background?.complete&&background.naturalWidth)ctx.drawImage(background,px(snapshot.origin),py([0,snapshot.origin[1]+extent]),extent*scale,extent*scale);"
        assert old_draw in t
        t=t.replace(old_draw,new_draw)
        t=t.replace('</body>',"<script>document.getElementById('v4MapMode').addEventListener('change',()=>drawMaps());</script></body>")
        marker=' function line(path,color,dash=[])'
        overlay=""" const viewPoint=task.viewpoint_pose_se2;
 if(viewPoint){ctx.strokeStyle='#df8c12';ctx.lineWidth=2;ctx.beginPath();ctx.arc(px(viewPoint),py(viewPoint),7,0,2*Math.PI);ctx.stroke();ctx.fillStyle='#df8c12';ctx.fillText('O 临时补看位',px(viewPoint)+9,py(viewPoint)-15)}
 const edge=snapshot.v4?.workarea_edge;
 if(edge?.point&&edge?.tangent){const a=edge.point.map((v,i)=>v-edge.tangent[i]*edge.span_m/2),b=edge.point.map((v,i)=>v+edge.tangent[i]*edge.span_m/2);line([a,b],'#b56812');ctx.fillStyle='#b56812';ctx.fillText('E 工作区前缘',px(edge.point)+7,py(edge.point)-8)}
 const region=snapshot.v4?.task_region;
 if(region?.region_center){const p=region.region_center;ctx.beginPath();ctx.arc(px(p),py(p),region.region_radius_m*scale,0,2*Math.PI);ctx.strokeStyle='#9d2aa2';ctx.setLineDash([4,4]);ctx.stroke();ctx.setLineDash([]);ctx.fillStyle='#9d2aa2';ctx.fillText('R 目标区域',px(p)+7,py(p)+15)}
 function line(path,color,dash=[])"""
        t=t.replace(marker,overlay,1)
        t=t.replace("[task.planning_waypoint_se2,'W 子目标',","[task.staging_pose_se2,'S 预停靠','#f06c9b'],[task.planning_waypoint_se2,'W 子目标',")
        t=t.replace("(s.strict?'通过':'未通过')","(s.strict==null?'未评分':s.strict?'通过':'未通过')").replace("(s.practical?'通过':'未通过')","(s.practical==null?'未评分':s.practical?'通过':'未通过')")
        t=t.replace("+(snapshot.uninitialized_map_evidence?' · 地图尚未初始化':'')",
            "+(snapshot.uninitialized_map_evidence?' · 地图尚未初始化':snapshot.map_evidence_time_s!=null&&snapshot.map_evidence_time_s<snapshot.time_s-1e-7?' · 地图证据停留于 '+snapshot.map_evidence_time_s.toFixed(1)+' s（定位丢失后未更新）':'')")
        t=t.replace('</main>','<section class="card"><h2>实际控制时间线</h2><canvas id="motionTimeline" style="height:130px"></canvas><pre id="transitState"></pre><p>绿：前进，橙：旋转，灰：零速度。点击可同步视频、点云及规划图。</p></section></main>')
        timeline=TIMELINE.replace("if(a.stage===2){x.fillStyle=a.applied[0]>1e-9?'#62c79b':Math.abs(a.applied[1])>1e-9?'#e9ad55':'#aebcc8';",
            "if(a.stage>=2){x.fillStyle=a.applied[0]<-1e-9?'#a36cce':a.applied[0]>1e-9?'#62c79b':Math.abs(a.applied[1])>1e-9?'#e9ad55':'#aebcc8';")
        t=t.replace('绿：前进，橙：旋转，灰：零速度。','绿：前进，橙：旋转，紫：倒车退出，灰：零速度。')
        marker=' function line(path,color,dash=[])'
        t=t.replace(marker,""" const returnPoint=snapshot.v3?.phase==='exit'?snapshot.v3?.staging_pose:snapshot.v3?.return_completed?.pose;
 if(returnPoint){ctx.fillStyle='#a149ad';ctx.fillRect(px(returnPoint)-4,py(returnPoint)-4,8,8);ctx.fillText(snapshot.v3?.phase==='exit'?(snapshot.v3?.recovery_exit?'R 恢复退出点':'R 固定返回点'):'R 已返回（当时估计）',px(returnPoint)+8,py(returnPoint)-8)}
 const observationPath=snapshot.v3?.transit_path;
 if(['exploration','bearing_observation'].includes(snapshot.v3?.transit_role)&&observationPath?.length){const point=observationPath[observationPath.length-1];ctx.fillStyle='#007a9b';ctx.fillText('O 下一观察位',px(point)+8,py(point)-8)}
 function line(path,color,dash=[])""")
        t=t.replace('</body>',timeline+'</body>')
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
