"""Build the canonical offline report using preserved, immutable evidence."""
import html
import json
import math
from pathlib import Path

ROOT=Path('/home/data/huangyehua/navigation')
OUT=ROOT/'reports/wam_nav_20261026'


def table(headers, rows):
    return '<table><thead><tr>'+''.join('<th>'+html.escape(str(h))+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(c))+'</td>' for c in r)+'</tr>' for r in rows)+'</tbody></table>'


def main():
    d=json.loads((OUT/'evidence/curated_results.json').read_text())
    m=json.loads((OUT/'archive_manifest.json').read_text())
    fine=d['fine_alignment_pilot_20261026/analysis.json']
    r1=d['lidar_fusion_pilot_20261025/analysis.json']
    r2=d['lidar_action_round2_20261025/analysis.json']
    r3=d['lidar_reverse_round3_20261026/analysis.json']
    r4=d['lidar_recovery_history_round4_20261026/analysis.json']
    full=d['training_1000/result.json']
    subs={}
    trials=[]
    def add(stage,variant,x,source):
        trials.append(dict(stage=stage,variant=variant,case=x.get('id',x.get('case_id')),
            outcome=x['outcome'],position_cm=x['position_error_m']*100,
            heading_rad=x['heading_error_rad'],sim_s=x['duration_sim_s'],source=source,
            strict_success=bool(x.get('strict_success',x['outcome']=='success')),
            fine_success=x.get('fine_success')))
    for folder,stage in [('test_v76_test3_20261024_run1','RGB 2400步'),('test_v76_test3_recollection1000_20261025','RGB 补录后')]:
        for x in d[folder+'/summary.json']['results']:add(stage,'RGB WAM',x,folder+'/summary.json')
    for x in d['lidar_fusion_pilot_20261025/closed_loop_val3/result.json']['results']:
        add('雷达 R1','LiDAR融合' if x.get('lidar_conditioning') else 'RGB对照',x,'lidar_fusion_pilot_20261025/closed_loop_val3/result.json')
    for x in r2['closed_loop']['trials']:add('雷达 R2',x['variant'],x,'lidar_action_round2_20261025/analysis.json')
    for x in r3['trials']:
        if x['variant']!='archived_forward':add('雷达 R3',x['variant'],x['result'],'lidar_reverse_round3_20261026/analysis.json')
    for x in r4['trials']:
        if x['variant']!='parent_reverse':add('雷达 R4',x['variant'],x['result'],'lidar_recovery_history_round4_20261026/analysis.json')
    for x in fine['trials']:add('末端精调',x['mode'],x,'fine_alignment_pilot_20261026/analysis.json')
    nav=[x for x in trials if x['stage']!='末端精调']
    assert len(nav)==45 and len(trials)==57, (len(nav),len(trials))
    assert sum(x['outcome']=='collision' for x in nav)==38
    subs['CARDS']=''.join(f'<div><b>{a}</b><span>{b}</span></div>' for a,b in [
        ('1149 / 27 / 24','有效 train / val / test'),('45','导航有效执行 · 反复使用6个旧初始状态'),('0','导航严格成功 · 不能作为总体概率估计'),('1 / 3','几何精调自主成功 · 学习各0/3')])
    subs['TIMELINE']=table(['阶段','规模／执行','主要结论'],[
        ['基础适配与离线训练','800→2400 步；149条train','离线改善，恒轮速基线仍强'],
        ['RGB 闭环第一轮','旧 test3，3次','0成功／3碰撞'],
        ['偏置诊断','train32＋val32，另16窗口采样诊断','原地转向误前进、采样敏感'],
        ['并发补录','1000条／276494帧；8卡×1实例','全部新增数据按用户要求加入train'],
        ['补录正式训练及复跑','新增10000步；旧test3再执行3次','离线ADE约1.93cm；仍0成功／3碰撞'],
        ['雷达R1','8×2×600步；6次闭环','专家风险读出改善，闭环全碰撞'],
        ['雷达R2','5×2×600步；6次闭环','访问状态风险收益未转成到达'],
        ['雷达R3','6次训练×600步；15次新增闭环','放开后退／动作token融合同样未达标'],
        ['雷达R4','4×2×1000步；12次新增闭环','40段恢复与历史／世界监督仍0成功'],
        ['倒退诊断','30次保存输入干预；0新物理执行','运动历史自延续证据，非安全撤退证明'],
        ['末端精调','838窗，2×1200步；12次有效执行','几何1/3，学习两个种子各0/3']])
    subs['ARCHITECTURE']=table(['模块','实际实现／复用','不能据此宣称'],[
        ['视觉主干','冻结 DINOv2-small；revision ed25f3a31f01632728cabb09d1542f84ab7b0056','已具备导航策略预训练'],
        ['图像生成编码','冻结 SD1.5 VAE；revision 451f4fe16113bff5a5d2269ed5ad43b0592e9a14','精确等同作者VAE配置'],
        ['统一导航策略','本地初始化条件器＋共享DiT；约94.9M','作者WAM-Nav checkpoint微调'],
        ['目标类型','类别目标；精调试验另有注册参考','原类别导航已经理解精确工位姿态'],
        ['雷达迁移','自有扫描预训练；NavRep前两层卷积对照','完整预训练雷达导航策略'],
        ['后期精调','DINO＋几何＋15.7万参数MLP','VLA／WAM预训练微调对照']])
    subs['PROTOCOL']=table(['项目','固定要求／事实'],[
        ['严格到达','位置≤0.08m；朝向≤0.12rad；可见／停车／无碰撞'],
        ['实用到达','位置≤0.20m；朝向≤0.30rad；可见／停车／无碰撞'],
        ['精调事后评分','位置≤0.03m；朝向≤0.05rad；自主完成'],
        ['精调在线停止','估计<0.025m／0.045rad；低轮速；保持0.6s'],
        ['机器人足迹','x[-0.2985,0.2775]m，y[-0.2375,0.2375]m'],
        ['精调常规膨胀余量','0.07375m；占据＋未知＋租约／制动检查'],
        ['频率与时钟','物理120Hz／底盘30Hz／观测10Hz（仿真时钟）；RPC时暂停物理'],
        ['旧test3','005 fridge／009 toaster／020 sink'],
        ['雷达val3','002 sink／007 stove／012 fridge'],
        ['精调3状态','009 toaster／020 sink／047 microwave（R16实际终端）']])
    subs['DATA']=table(['数据阶段','规模','使用边界'],[
        ['原始轨迹','200条＝149train＋27val＋24test','原始录制保留'],
        ['新增补录','1000条／276494帧','有效划分全部train；原val/test保持'],
        ['全量训练窗口','93855train／2501val','26个family与保留旧val/test重叠'],
        ['R1扫描试验','80train轨迹／1280窗；val27／324窗','3063帧同步C1-like扫描；本轮test读取0'],
        ['R2访问状态','5条train／119状态','仅几何风险标签，无专家纠正动作'],
        ['R3恢复','5段／405窗','真实专家执行和对应未来RGB'],
        ['R4恢复','40段／7397帧／3701窗','12段含后退再前进；全部train'],
        ['精调训练','40条来源／838近目标窗','仅5窗横向偏差>5cm；0窗>8cm']])
    subs['RENDER']=table(['配置','实测总吞吐','解释'],[
        ['单卡1实例','12.56 FPS','120帧，同质量，含PNG编码／IO'],
        ['单卡2实例','12.41 FPS','240帧，单实例各约6.2FPS'],
        ['8卡各1实例','25.06 FPS','960帧；不线性扩展'],
        ['8卡各2实例','未形成可用完成基准','初始化失败／响应超时'],
        ['GPU工作区间重叠','88.42%','不能证明shader同时执行或吞吐提升']])
    before=d['local_full_v1/full_validation_before.json']['metrics'];after=d['local_full_v1/full_validation.json']['metrics']
    offline=[('800步（完整val）',before),('2400步（完整val）',after),('补录正式训练前',full['initial_validation']),('补录正式最后一步12400',full['final_validation'])]
    subs['OFFLINE']=table(['检查点／时点','窗口','ADE cm','前0.3s ADE cm','恒轮速ADE cm','停车P／R'],[
        [name,v['windows'],f"{v['ade_m']*100:.3f}",f"{v['short_ade_m']*100:.3f}",f"{v['constant_twist_ade_m']*100:.3f}",f"{v['stop_precision']*100:.1f}% / {v['stop_recall']*100:.1f}%"] for name,v in offline])
    subs['OFFLINE_CHART']='<div class="bar-chart">'+''.join(f'<div class="bar-row"><span>{name}</span><div><i style="width:{v["ade_m"]*100/8*100:.2f}%"></i></div><b>{v["ade_m"]*100:.2f}</b></div>' for name,v in offline)+'</div>'
    subs['RGB_TRIALS']=table(['阶段','案例','结果','仿真s','位置cm','朝向rad'],[
        [x['stage'],x['case'],x['outcome'],f"{x['sim_s']:.2f}",f"{x['position_cm']:.2f}",f"{x['heading_rad']:.3f}"] for x in trials[:6]])
    subs['LIDAR1']=table(['方案（两seed平均）','风险AP','危险漏判%','冻结探针AP','轨迹ADE cm'],[
        [x['variant'],f"{x['risk_AP']:.4f}",f"{x['risk_miss']*100:.2f}",f"{x['frozen_probe_AP']:.4f}",f"{x['ade_m']*100:.3f}"] for x in r1['summary']])
    subs['LIDAR2']=table(['方案（两seed平均）','训练参数M','访问风险AP','访问漏判%','专家ADE cm'],[
        [x['variant'],f"{x['trainable_parameters']/1e6:.2f}",f"{x['visited_risk_AP']:.4f}",f"{x['visited_risk_miss']*100:.2f}",f"{x['expert_ade_m']*100:.3f}"] for x in r2['summary']])
    w=r2['world'];subs['WORLD2']=table(['预测方法','共同扇区MAE cm'],[
        ['raw_action_mlp',f"{w['means']['raw_action_mlp']['mae_m']*100:.3f}"],['normalized_film',f"{w['means']['normalized_film']['mae_m']*100:.3f}"],['几何warp',f"{w['geometric_warp_mae_m']*100:.3f}"],['warp＋残差',f"{w['means']['warp_residual']['mae_m']*100:.3f}"]])
    subs['LIDAR3']=table(['新增执行方案','成功／3','碰撞','其他结果'],[[k,'0',v.get('collision',0),'; '.join(f'{a}={b}' for a,b in v.items() if a!='collision')] for k,v in r3['outcomes'].items() if k!='archived_forward'])
    subs['LIDAR4']=table(['新增执行方案','成功／3','碰撞','其他结果'],[[k,'0',v.get('collision',0),'; '.join(f'{a}={b}' for a,b in v.items() if a!='collision')] for k,v in r4['outcomes'].items() if k!='parent_reverse'])
    reverse=d['lidar_recovery_history_round4_20261026/reverse_forensics/result.json']
    names={'recorded_inputs':'原样输入','lidar_replaced_with_29p5s':'雷达替换为29.5s','rgb_replaced_with_29p5s':'RGB替换为29.5s','wheel_history_replaced_with_29p5s':'运动历史替换为29.5s','rgb_and_wheel_replaced_with_29p5s':'RGB＋运动替换为29.5s','all_lidar_residual_gates_disabled':'关闭全部雷达残差门控'}
    subs['REVERSE']=table(['30.0s时的保存输入干预','请求v m/s','请求ω rad/s'],[[names[x['intervention']],f"{x['command_vw'][0]:.4f}",f"{x['command_vw'][1]:.4f}"] for x in reverse['sensitivity_replays'] if x['time_s']==30.0])
    subs['FINE']=table(['案例','方案','自主结果','位置cm','朝向°','被拦帧'],[[x['case_id'],x['mode'],x['outcome'],f"{x['position_error_m']*100:.2f}",f"{math.degrees(x['heading_error_rad']):.2f}",x['blocked_observations']] for x in fine['trials']])
    subs['FINE_SUMMARY']=table(['方案','严格／精调成功','记录接触','平均位置cm','平均朝向°'],[[k,f"{v['strict_success']}/3 / {v['fine_success']}/3",v['collisions'],f"{v['mean_position_cm']:.2f}",f"{v['mean_heading_deg']:.2f}"] for k,v in fine['summary'].items()])
    subs['JUDGEMENT']=table(['问题','当前证据支持','仍不支持的结论'],[
        ['更多轨迹有用吗','改善离线预测、转向动作和停车拟合','仅扩量就能解决闭环碰撞'],
        ['雷达融入latent了吗','风险读出／干预显示部分几何可用','已学会避障、未来世界预测可靠'],
        ['允许后退有用吗','解除单向限制，部分局部状态可接近','自动获得安全恢复策略'],
        ['世界模型有优势吗','当前已知运动下几何warp明显更强','视觉生成质量代表碰撞预测能力'],
        ['WAM优于SLAM吗','此固定厨房对照尚无优势证据','能替代R16或泛化优势已验证'],
        ['是否需要学习精调','现阶段优先修交接、空间与控制','3例失败证明学习永远无用'],
        ['未来训练什么','有明确残余误差再做有界小模型对照','现阶段必须投入完整VLA／WAM']])
    stages=list(dict.fromkeys(x['stage'] for x in trials))
    subs['STAGE_OPTIONS']=''.join(f'<option value="{html.escape(x)}">{html.escape(x)}</option>' for x in stages)
    usage=json.loads((OUT/'disk_usage_before_after.json').read_text())
    receipt=json.loads((OUT/'cleanup_receipt.json').read_text()) if (OUT/'cleanup_receipt.json').exists() else None
    if receipt:
        detail=(f"已完成清理；删除 {receipt['deleted_entries']:,} 个文件／软链接条目。原 R16 与划分保护校验通过，{receipt['preserved_model_count']} 份关键研究权重保留。")
        if 'saved_bytes' in usage:detail+=f" 按清理前后目录实际分配统计，净释放约 {usage['saved_bytes']/2**30:.2f} GiB（{usage['saved_bytes']/1e9:.2f} GB）。"
        subs['CLEANUP']=html.escape(detail)
    else:subs['CLEANUP']='证据与模型已校验归档；大体积结果清理将在报告检查和 AGENTS 索引完成后执行。本提示在清理回执生成后更新。'
    subs['ARCHIVE_FILES']=table(['文件／目录','用途'],[
        ['WAM_Nav_Experiment_Report.html','本总报告；单文件离线表格与数据下载'],
        ['evidence/curated_results.json','支撑所有章节的原始关键JSON'],
        ['evidence/structured_evidence.zip','原始结果、命令日志、轨迹、协议、源码快照'],
        ['history/','去重后原样历史HTML，保留内嵌完整视频'],
        ['archive_manifest.json','证据／模型SHA256、原路径→新路径'],
        ['inventory_before.json','清理范围每个文件的原始大小／链接信息'],
        ['cleanup_receipt.json','实际删除、数据迁移与保护校验'],
        ['disk_usage_before_after.json','实际分配空间前后计量'],
        ['report_browser_validation.json','离线桌面／手机、筛选、下载与链接检查']])
    titles={
        'local_full_v1/index.html':'初始全量训练与离线验证',
        'diagnosis_20261024/index.html':'前进偏置和采样诊断',
        'test_v76_test3_20261024_run1/index.html':'旧WAM三例真实闭环',
        'recollection_20261024/plan.html':'1000条补录计划',
        'recollection_20261024/recollection_execution.html':'并发渲染与补录完成',
        'test_v76_test3_recollection1000_20261025/index.html':'新增1000条后同三例闭环',
        'lidar_token_research_20261025/index.html':'雷达编码与预训练方案调研（历史时点）',
        'lidar_fusion_pilot_20261025/index.html':'雷达第一轮：表示融合',
        'lidar_action_round2_20261025/index.html':'雷达第二轮：风险与世界几何',
        'lidar_reverse_round3_20261026/index.html':'雷达第三轮：后退与动作通路',
        'lidar_recovery_history_round4_20261026/index.html':'雷达第四轮：恢复／历史／世界监督',
        'lidar_recovery_history_round4_20261026/reverse_forensics/WAM_Nav_Reverse_Diagnosis.html':'长距离倒退诊断',
        'fine_alignment_pilot_20261026/Kitchen_Fine_Alignment_Pilot.html':'末端精调12次执行完整视频',
        'training_final.html':'新增10000步正式训练完整结果',
        'training_start.html':'正式训练启动时点记录'}
    history=[];seen=set()
    for x in m['history']:
        if x['path'] in seen:continue
        seen.add(x['path']);original=x['original'];key=original.split('/outputs/')[-1] if '/outputs/' in original else Path(original).name
        title=titles.get(key,key)
        history.append(f'<li><a href="{html.escape(x["path"])}">{html.escape(title)}</a> <small>{(OUT/x["path"]).stat().st_size/2**20:.2f} MiB</small></li>')
    subs['HISTORY']=''.join(history)
    selected=[x for x in m['models'] if x['original'].endswith(('local_pilot_v1/best.pt','local_full_v1/best.pt','training_run/full/best.pt','fine_alignment_pilot_20261026/policy_seed17.pt','fine_alignment_pilot_20261026/policy_seed18.pt','history_risk_seed17/adapter.pt'))]
    subs['MODELS']=table(['模型','保留路径（相对工作区）','SHA256'],[[x['original'].split('/outputs/')[-1] if '/outputs/' in x['original'] else '补录1000条 best',str(Path(x['path']).relative_to(ROOT)),x['sha256']] for x in selected])
    report_data=dict(created='2026-10-26',trials=trials,counts=dict(navigation_executions=len(nav),unique_navigation_starts=len(set(x['case'] for x in nav)),navigation_collisions=sum(x['outcome']=='collision' for x in nav),fine_executions=12,unique_fine_starts=3),
        sources=list(d),offline=[dict(name=n,metrics=v) for n,v in offline],fine_summary=fine['summary'],
        lidar1=r1['summary'],lidar2=r2['summary'],lidar3_outcomes=r3['outcomes'],lidar4_outcomes=r4['outcomes'],
        reverse30=[x for x in reverse['sensitivity_replays'] if x['time_s']==30.0],
        cleanup=receipt,disk_usage=usage,
        limitations=['Repeated existing same-kitchen cases, not independent new generalization tests','Not author navigation checkpoint fine-tuning','Simulation pauses during inference','No new experiments in this consolidation'])
    (OUT/'report_data.json').write_text(json.dumps(report_data,ensure_ascii=False,indent=2)+'\n')
    body=(OUT/'report_source.html').read_text()
    for k,v in subs.items():body=body.replace('@@'+k+'@@',v)
    assert '@@' not in body
    toc=''.join(f'<a href="#{i}">{t}</a>' for i,t in [('scope','任务与实验总览'),('implementation','实际模型与权重'),('protocol','协议与传感器'),('data','数据与并发补录'),('rgb','基础WAM与闭环'),('lidar1','雷达R1：条件融合'),('lidar2','雷达R2：动作风险'),('lidar3','雷达R3：后退与tokens'),('lidar4','雷达R4：历史与世界'),('reverse','倒退行为诊断'),('rollout','多轨迹与预训练'),('fine','末端精调验证'),('judgement','综合判断'),('next','后续优先级'),('trials','执行明细筛选'),('archive','归档与清理'),('sources','来源')])
    css='''*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:24px}body{margin:0;background:#f2f5f6;color:#20313a;font:16px/1.85 system-ui,-apple-system,"Noto Sans CJK SC","Microsoft YaHei",sans-serif}a{color:#086f78;text-decoration:none}a:hover{text-decoration:underline}aside{position:fixed;inset:0 auto 0 0;width:230px;padding:32px 22px;background:#102b35;color:#def0ed;overflow:auto}aside strong{font-size:19px;display:block;margin-bottom:20px}aside a{display:block;color:#c5ddd9;padding:7px 0;font-size:13px;line-height:1.5}main{margin-left:230px;padding:36px;max-width:1500px}.hero,section{background:white;border:1px solid #dee8e8;border-radius:14px;padding:32px 36px;margin:0 0 24px;min-width:0;box-shadow:0 4px 18px #112b3505}h1{font-size:35px;line-height:1.35;letter-spacing:-.5px;margin:10px 0 12px}h2{font-size:24px;line-height:1.5;margin:0 0 24px;color:#103e49}h3{font-size:18px;margin:26px 0 10px}p{margin:12px 0}.eyebrow{font-size:11px;letter-spacing:2px;font-weight:700;color:#328079}.subtitle{color:#476c74;font-size:19px}.meta,.note,small{font-size:12px;color:#697e84}.callout{background:#e8f4ef;border-left:4px solid #21896d;border-radius:5px;padding:18px 20px;margin:24px 0;line-height:1.8}.callout p{font-size:14px}.neutral{background:#f0f4f6;border-color:#647d8a}.cards{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:24px 0}.cards>div{padding:18px;background:#f3f7f8;border-radius:8px}.cards b{display:block;font-size:27px;color:#0b6d67;line-height:1.4}.cards span{font-size:12px;color:#527078}.table-wrap{max-width:100%;overflow:auto;border:1px solid #dce7e8;border-radius:8px;margin:20px 0}table{border-collapse:collapse;width:100%;font-size:13px;line-height:1.65}th,td{text-align:left;vertical-align:top;padding:12px 14px;border-bottom:1px solid #e7eded;overflow-wrap:anywhere}th{background:#edf4f4;color:#254d56;font-size:12px}tr:last-child td{border-bottom:0}tr:nth-child(even){background:#fafcfc}code{font:12px/1.7 ui-monospace,monospace;background:#f1f5f5;padding:2px 4px;border-radius:3px;overflow-wrap:anywhere}.flow{display:flex;flex-wrap:wrap;align-items:center;justify-content:center;gap:12px;background:#f6f9f9;padding:20px;border-radius:8px;font-size:12px;text-align:center}.flow span{border:1px solid #bcd7d4;background:white;padding:12px;border-radius:8px}.actions{display:flex;flex-wrap:wrap;gap:10px}button,select{font:inherit;font-size:13px;max-width:100%;border:1px solid #bacfce;border-radius:6px;padding:9px 13px;background:#fff;color:#174b50}button{cursor:pointer}button:first-child{background:#126b65;color:white;border-color:#126b65}.filters{display:flex;flex-wrap:wrap;gap:16px;align-items:center;font-size:13px}.filters label{display:flex;gap:8px;align-items:center}#trial-count{color:#697e84}.bar-row{display:grid;grid-template-columns:160px 1fr 48px;gap:14px;align-items:center;margin:12px 0;font-size:12px}.bar-row>div{height:18px;background:#eef4f3;border-radius:3px}.bar-row i{display:block;height:100%;background:linear-gradient(90deg,#64b5a0,#12796d);border-radius:3px}.history-links{columns:2;column-gap:36px;padding-left:20px;font-size:14px}.history-links li{break-inside:avoid;margin:8px 0}.footer{border-top:1px solid #e1e9e9;padding-top:20px;color:#648087;font-size:12px}ol{padding-left:24px}li{margin:12px 0}section{scroll-margin-top:20px}@media(max-width:1000px){aside{width:185px;padding:24px 16px}main{margin-left:185px;padding:20px}.hero,section{padding:26px}.cards{grid-template-columns:repeat(2,minmax(0,1fr))}}@media(max-width:700px){aside{position:relative;width:auto;height:auto;padding:16px 20px}aside nav{display:flex;overflow:auto;gap:18px}aside a{white-space:nowrap;padding:3px 0}aside strong{margin-bottom:10px;font-size:16px}main{margin-left:0;padding:12px}.hero,section{padding:22px 18px;border-radius:9px}h1{font-size:27px}h2{font-size:21px}.subtitle{font-size:16px}body{font-size:15px;line-height:1.9}.cards{gap:8px}.cards>div{padding:12px}.cards b{font-size:22px}.history-links{columns:1}.bar-row{grid-template-columns:105px 1fr 35px;gap:8px;font-size:10px}td,th{padding:10px 9px}table{min-width:540px}.flow{gap:8px;padding:12px}.callout{padding:14px}.filters label{width:100%}.filters select{flex:1}}@media print{aside,.actions,.filters{display:none}main{margin:0;padding:0;max-width:none}body{background:white;font-size:11px}.hero,section{padding:15px;border:0;box-shadow:none;break-inside:auto}h2,h3{break-after:avoid}.table-wrap{overflow:visible}table{min-width:0}a{color:inherit;text-decoration:none}.cards b{font-size:20px}.history-links{columns:1}}'''
    js='''const data=JSON.parse(document.getElementById('report-data').textContent);const tbody=document.querySelector('#trial-table tbody');function render(){const s=document.getElementById('stage-filter').value,o=document.getElementById('outcome-filter').value;const rows=data.trials.filter(x=>(s==='all'||x.stage===s)&&(o==='all'||(o==='success'?x.strict_success:o==='other'?!['collision','timeout','success'].includes(x.outcome):x.outcome===o)));tbody.replaceChildren(...rows.map(x=>{const tr=document.createElement('tr');for(const v of [x.stage,x.variant,x.case,x.outcome,x.position_cm.toFixed(2),x.heading_rad.toFixed(3),x.sim_s.toFixed(2)]){const td=document.createElement('td');td.textContent=v;tr.append(td)}return tr}));document.getElementById('trial-count').textContent=rows.length+' / '+data.trials.length+' 次有效执行'}document.querySelectorAll('select').forEach(x=>x.addEventListener('change',render));render();document.getElementById('print-report').onclick=()=>window.print();document.getElementById('download-data').onclick=()=>{const u=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)+'\\n'],{type:'application/json'}));const a=document.createElement('a');a.href=u;a.download='WAM_Nav_Experiment_Report_Data.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),5000)};'''
    payload=json.dumps(report_data,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
    out='<!doctype html><html lang="zh-CN"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="color-scheme" content="light"><title>WAM-Nav 实验总报告 · 2026-10-26</title><style>'+css+'</style></head><body><aside><strong>WAM-Nav 实验归档</strong><nav>'+toc+'</nav></aside><main>'+body+'</main><script type="application/json" id="report-data">'+payload+'</script><script>'+js+'</script></body></html>'
    (OUT/'WAM_Nav_Experiment_Report.html').write_text(out)
    print(json.dumps(dict(bytes=len(out.encode()),trials=len(trials),navigation=len(nav),sections=17),ensure_ascii=False))


if __name__=='__main__':main()
