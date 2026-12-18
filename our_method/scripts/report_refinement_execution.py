"""Single-file delivery of repair ablations, stopping-set follow-up and transfer."""
import argparse
import base64
import json
from pathlib import Path
import html
import hashlib

ROOT=Path(__file__).resolve().parents[1]
STAGES=[('repair','交接与 MPC 修复', 'slam_handoff_mpc_recovery_20261026_v2_run2','SLAM_Handoff_MPC_Recovery_Report.html'),
        ('stopping_set','原容差内停车集合','admissible_stopping_set_20261026_v3','Admissible_Stopping_Set_Report.html'),
        ('transfer','冻结控制器迁移复测','refinement_transfer_20261026_v3_run2','Admissible_Stopping_Set_Report.html')]


def run(output):
    output.mkdir(parents=True,exist_ok=True)
    phases={};sources={}
    for key,title,name,report in STAGES:
        folder=ROOT/'outputs'/name
        document=(folder/report).read_text()
        payload=document.split('<script id="data" type="application/json">',1)[1].split('</script>',1)[0]
        phases[key]=dict(title=title,**json.loads(payload))
        assert phases[key]['data']==json.loads((folder/'analysis.json').read_text())
        sources[key]=dict(folder=str(folder),report_sha256=hashlib.sha256((folder/report).read_bytes()).hexdigest(),
            validation=json.loads((folder/'validation_audit.json').read_text()),
            browser_validation=json.loads((folder/'report_browser_validation.json').read_text()))
        assert sources[key]['validation']['passed'] and sources[key]['browser_validation']['passed']
    repair=phases['repair']['data']['summary'];region=phases['stopping_set']['data']['summary'];transfer=phases['transfer']['data']['summary']
    trials=[dict(stage=key,**row) for key,phase in phases.items() for row in phase['data']['trials']]
    findings=[
        f'旧三例中，旧激光伺服精调成功 {repair["legacy_scan_servo"]["fine_success"]}/3；完整交接＋修正 MPC 为 '
        f'{repair["restored_mpc"]["fine_success"]}/3。平均终点位置误差分别为 {repair["legacy_scan_servo"]["mean_position_cm"]:.2f} cm 和 '
        f'{repair["restored_mpc"]["mean_position_cm"]:.2f} cm，平均朝向误差分别为 {repair["legacy_scan_servo"]["mean_heading_deg"]:.2f}° 和 '
        f'{repair["restored_mpc"]["mean_heading_deg"]:.2f}°。平均值包含失败执行。',
        f'保持控制器不变，在058／063／096三个未用于本轮精调调参的原 R16 停车状态上，精确参考点 MPC 成功 '
        f'{transfer["restored_mpc"]["fine_success"]}/3，平均位置误差 {transfer["restored_mpc"]["mean_position_cm"]:.2f} cm。'
        '这些仍是同厨房既有案例，不是整个工程全新的留出测试。',
        f'预停靠恢复与视觉融合在旧三例中分别成功 {repair["recovery_mpc"]["fine_success"]}/3、'
        f'{repair["visual_recovery_mpc"]["fine_success"]}/3。不能由本轮宣称它们增加成功案例。',
        f'原停车容差内的可行终点集合在旧三例成功 {region["region_mpc"]["fine_success"]}/3，'
        f'固定点目标为 {region["restored_mpc"]["fine_success"]}/3；迁移三例分别为 '
        f'{transfer["region_mpc"]["fine_success"]}/3 与 {transfer["restored_mpc"]["fine_success"]}/3。'
        '候选始终在原在线停车阈值以内，所有评分仍相对于原工位坐标。',
        'microwave 初始拦截已定位为缺少 R16 原始历史激光查询；复制完整占据图仍不足够。恢复当前＋独立历史扇区查询后，同一足迹可以通过，原占据格与 7.375 cm 余量保持。后续失败不能再简单解释为“最初不能启动”。',
        '本次完成的是实际 R16 归档终端的精调接管、恢复模块与冻结复测，尚未重跑从原任务起点开始的完整导航，也未验证在线提前接管时机。默认 R16 导航器未切换。',
    ]
    data=dict(stages={key:phase['data'] for key,phase in phases.items()},trials=trials,findings=findings,
        new_physical_executions=len(trials),unique_initial_states=len({row['case_id'] for row in trials}),
        failed_startup_physical_trials=0,training_runs=0,original_R16_unchanged=True,sources=sources,
        tests=json.loads((output/'test_validation.json').read_text()),
        r16_retest_compatibility=json.loads((output/'r16_compatibility_validation.json').read_text()))
    (output/'analysis.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    summary=''
    for key,phase in phases.items():
        for mode,row in phase['data']['summary'].items():
            summary+=f'<tr><td>{phase["title"]}</td><td>{phase["names"][mode]}</td><td>{row["fine_success"]}/3</td>'
            summary+=f'<td>{row["collisions"]}/3</td><td>{row["mean_position_cm"]:.2f}</td><td>{row["mean_heading_deg"]:.2f}</td></tr>'
    payload=json.dumps(dict(phases=phases,data=data),ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
    diagnose=ROOT/'outputs/slam_handoff_mpc_recovery_20261026_v2_run2/microwave_handoff_diagnosis.png'
    diagnostic='data:image/png;base64,'+base64.b64encode(diagnose.read_bytes()).decode()
    document='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SLAM末端精调修复与冻结复测</title><style>
body{margin:0;background:#eff3f7;color:#1b2d42;font:16px/1.75 system-ui,sans-serif}main{max-width:1180px;margin:32px auto;padding:0 20px}h1{font-size:30px}h2{font-size:21px}section{background:white;border:1px solid #dce3ea;border-radius:12px;padding:22px;margin:20px 0}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px}td,th{text-align:left;border-bottom:1px solid #e4e8ed;padding:9px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:18px}video,img{width:100%;border-radius:7px}select,button{padding:8px;margin:8px 4px}.note{border-left:4px solid #b88e3c;padding-left:14px}small{color:#63758a}@media(max-width:700px){.pair{grid-template-columns:1fr}main{padding:0 12px}h1{font-size:25px}section{padding:15px}}</style>
<main><small>2026-10-26 · 独立归档 · 无训练 · 单文件离线视频报告</small><h1>SLAM 末端精调：交接修复、MPC 与冻结复测</h1><section><p><b>本次新增 27 次物理执行／6 个初始状态，分三阶段记录，不能合并当作27个独立新任务。</b></p>FINDINGS</section>
<section class="scroll"><h2>分阶段结果</h2><table><thead><tr><th>阶段</th><th>方案</th><th>精调成功</th><th>碰撞</th><th>平均终点位置 cm</th><th>平均朝向 °</th></tr></thead><tbody>SUMMARY</tbody></table><p>精调评分保持≤3 cm／0.05 rad，另要求自主结束、实际停稳、目标可见且无碰撞。在线阈值保持估计位置&lt;2.5 cm、朝向&lt;0.045 rad、低轮速持续0.6 s。数值进入范围但超时，仍是失败。</p></section>
<section><h2>查看全部实际执行</h2><label>阶段 <select id="stage"></select></label><label>案例 <select id="case"></select></label><div class="pair"><div><select id="left"></select><video id="vl" controls playsinline preload="metadata"></video><p id="rl"></p></div><div><select id="right"></select><video id="vr" controls playsinline preload="metadata"></video><p id="rr"></p></div></div><button id="sync">同步从头播放</button><img id="plot" alt="实际误差与位姿估计误差曲线"><p><small>物理位姿只做事后评分，没有传入控制器。视频使用仿真时间；同步推理时暂停物理。</small></p></section>
<section><h2>已落实的修复</h2><p><b>完整交接：</b>保留原SLAM坐标系中的地图、近期原始激光、实际配准质量和观测年龄；使用两份同一底盘位姿的估计计算工位与地图关系，不旋转栅格、不通过真值对齐。恢复 R16 原有双视角扇区查询后，不改变占据图和安全余量。</p><img src="DIAGNOSTIC" alt="恢复原有原始激光查询前后的同一足迹"><p><b>MPC：</b>按实际经过时间推进0.6秒控制结点，在优化中加入障碍与未知区域代价；以30 Hz检查候选轨迹及刹停尾段，执行前仍检查0.2秒指令有效期与所有提前刹停分支。速度上限保持0.10 m/s、0.60 rad/s。</p><p><b>恢复与终点：</b>恢复最多两次搜索已知可行的预停靠路线，使用带符号圆弧跟踪短退重进；没有完整路线时明确失败。停车集合只从半径≤2 cm、朝向为零的固定候选选择，原评分参考和原在线停车条件均不改变。</p></section>
<section><h2>证据边界与下一步</h2><p>旧三例为009 toaster／020 sink／047 microwave；迁移三例为058 stove／063 sink／096 sink。后者未用于本轮精调调参，控制器在执行前冻结，但都是原 R16 开发过的同厨房案例，不能作为跨场景或全工程全新留出证据。</p><p class="note">完整地图交接和MPC修正的末端效果，与“从任务起点开始就能稳定完成导航”是两项不同验证。本轮没有重跑完整粗导航，在线提前交接与预停靠选择还需要单独的全流程验证；本报告不把归档终端复现称为新的完整导航成功。</p><p>已有工作位姿示教提供了原类别导航没有的信息。单层C1、理想静态厨房与准确相机标定也限制外推。推理暂停物理，不能据仿真时钟上的10 Hz观测承诺实机实时控制。</p><p>341项工程测试通过；源码、输入和结果哈希、每次初始化、逐物理步跳变、在线输入字段、停车候选范围及全部离线视频均校验。原R16十例准备检查也通过，103份原验证运行源码、初始化和参考轨迹保持；十例启动器仅适配新增独立研究模块的源码快照校验。首批仿真启动失败为0次物理执行，日志保留；整批重跑，没有按控制器表现选择性重试。</p><button id="download">下载全部结果与协议 JSON</button></section>
<script id="data" type="application/json">PAYLOAD</script><script>const R=JSON.parse(document.getElementById('data').textContent);for(const [key,p]of Object.entries(R.phases))document.getElementById('stage').add(new Option(p.title,key));function phase(){return R.phases[document.getElementById('stage').value]}function update(){const p=phase(),id=document.getElementById('case').value;for(const [side,v,r]of [['left','vl','rl'],['right','vr','rr']]){const mode=document.getElementById(side).value;document.getElementById(v).poster=p.posters[id+'_'+mode];document.getElementById(v).src=p.videos[id+'_'+mode];const row=p.data.trials.find(x=>x.case_id===id&&x.mode===mode);document.getElementById(r).textContent=(row.position_error_m*100).toFixed(2)+' cm / '+(row.heading_error_rad*180/Math.PI).toFixed(2)+'° / '+row.outcome}document.getElementById('plot').src=p.pictures[id]}function changeStage(){const p=phase(),cases=document.getElementById('case');cases.replaceChildren();for(const id of [...new Set(p.data.trials.map(r=>r.case_id))])cases.add(new Option(id,id));for(const side of ['left','right']){const s=document.getElementById(side);s.replaceChildren();for(const [key,name]of Object.entries(p.names))s.add(new Option(name,key))}const names=Object.keys(p.names);document.getElementById('left').value=p.names.restored_mpc?'restored_mpc':names[0];document.getElementById('right').value=p.names.region_mpc?'region_mpc':p.names.recovery_mpc?'recovery_mpc':names.at(-1);update()}document.getElementById('stage').addEventListener('change',changeStage);for(const id of ['case','left','right'])document.getElementById(id).addEventListener('change',update);document.getElementById('sync').onclick=()=>{for(const id of ['vl','vr']){const v=document.getElementById(id);v.currentTime=0;v.play().catch(()=>{})}};document.getElementById('download').onclick=()=>{const u=URL.createObjectURL(new Blob([JSON.stringify(R.data,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=u;a.download='slam_refinement_execution_results.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)};changeStage();window.executionReport=R;</script></main></html>'''
    for key,value in [('FINDINGS',''.join('<p>'+html.escape(x)+'</p>' for x in findings)),('SUMMARY',summary),('DIAGNOSTIC',diagnostic),('PAYLOAD',payload)]:document=document.replace(key,value)
    report=output/'SLAM_Refinement_Execution_Report.html';report.write_text(document)
    (output/'report_source.py').write_bytes(Path(__file__).read_bytes())
    print(report);print(json.dumps({key:p['data']['summary'] for key,p in phases.items()},ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output.resolve())
