"""Standalone implementation evidence; no new navigation results or video."""
import json
from pathlib import Path

OUT=Path(__file__).resolve().parent
def read(name):return json.loads((OUT/name).read_text())
gate=read('engineering_01/engineering_gate.json')
far=read('range_observation_replay.json')
sink=read('observation_replay.json')
integration=read('integration_validation.json')
probes=read('causal_route_probes.json')
assert gate['passed']==gate['total']==2353 and gate['all_checks_passed']
assert far['passed'] and sink['passed'] and integration['passed']
samples=[next(r for r in far['details'] if r['sequence']==i) for i in (195,395,680)]
rows=''.join(f'<tr><td>{r["time_s"]:.1f} 秒</td><td>未裁切／深度未就绪</td><td>交回原探索器</td><td>未提交</td></tr>' for r in samples)
probe_rows=''.join('<li>'+f'{r["time_s"]:.1f} 秒旧状态：'+(
    f'方向引导选出观察路径，首个候选指令为线速度 {r["command_vw"][0]:.3f} 米/秒、角速度 {r["command_vw"][1]:.3f} 弧度/秒，通过原生全部提前制动与外接圆检查。'
    if r['nonzero_certified_action'] else
    '当前地图不支持该候选动作，保留原限制，没有把 RGB 方向当作通行权限。')+'</li>' for r in probes['probes'])
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>v19 优化与验证 · 无有效深度时继续探索</title><style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f9;color:#182435;font:16px/1.8 system-ui,sans-serif}main{max-width:1050px;margin:auto;padding:30px 22px 60px}h1{font-size:30px;line-height:1.4}h2{font-size:22px;margin:0 0 12px}section{background:white;border:1px solid #dce2e9;border-radius:12px;padding:24px;margin-top:22px}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}.cards div{padding:18px;background:#eaf4ef;border-radius:10px}.cards strong{display:block;font-size:27px;color:#196347}a{color:#155ea6;overflow-wrap:anywhere}table{border-collapse:collapse;width:100%;min-width:620px}td,th{text-align:left;padding:13px;border-bottom:1px solid #dce2e9}.scroll{overflow:auto}small,.note{color:#526174}.flow{display:flex;gap:12px;flex-wrap:wrap}.flow span{padding:10px 14px;background:#edf2fa;border-radius:8px}code{overflow-wrap:anywhere}li{margin:8px 0}.pending{background:#fff3d8;padding:14px;border-radius:8px}@media(max-width:600px){main{padding:18px 14px}.cards{grid-template-columns:1fr}h1{font-size:25px}section{padding:18px}}
</style><main><small>2026-11-16 · rgbd-v4-target-centered-dev-v19 · 独立候选</small>
<h1>先取得有效深度，再停稳确认目标</h1><p>修正 v18 在远处识别到目标后反复停车的问题。复用已有方向引导、地图检查及停稳确认机制，新增数值参数为 0。</p>
<div class="cards"><div><strong>2353 / 2353</strong>完整工程检查通过</div><div><strong>85 / 85</strong>无深度完整检测不再触发观测停车</div><div><strong>0</strong>本轮新增闭环导航</div></div>
<section><h2>改了什么</h2><p>先前“掩码没有碰边”就会触发停车。现在必须先通过原来的有效深度、聚类和实例关联检查，才允许为了目标几何确认而停车。没有可用距离时，RGB 继续提供方向，原探索器根据地图选择路径。</p>
<div class="flow"><span>RGB 提供目标方向</span><span>地图认证短途探索</span><span>深度测量通过</span><span>停稳两次一致确认</span></div>
<p>深度上限仍为 2.88 米，最低深度点数仍为 20；裁切更新、阶段 2 短途后退、长期地图和原生提前制动检查保留。默认最终版 v17 与 v18 失败结果保持。</p></section>
<section><h2>真实远处案板观测回放</h2><p>v18 原运行中，案板中心约距相机 4.19～4.23 米；85 次未裁切观测的案板几何全部在深度上限以外。按原始同帧 RGB-D、SAM 和估计位姿回放 137 次观测，新版不会为这些无深度检测建立虚假的目标位置。</p><div class="scroll"><table><thead><tr><th>原录像时间</th><th>实际观测</th><th>v19 观测分支</th><th>目标几何</th></tr></thead><tbody>ROWS</tbody></table></div>
<p class="note">回放验证测量与控制交接组件，没有执行这些替代决策后的运动。不能把旧录像的后续画面当作 v19 的新轨迹。</p></section>
<section><h2>地图与动作仍独立检查</h2><ul>PROBE_ROWS</ul><p>两个探针各自只使用该时刻以前的原始数据重建地图，未使用未来帧或场景真值。取消错误的观测停车，不会跳过当前空间、定位或制动要求。</p><p class="pending"><b>尚未验证：</b>v19 完整连续转移、恢复过程和到位精度。已准备原 case12，RTX／Sim 6.2 PhysX、原初态和 240 秒预算；尚未启动新相机、物理闭环或语义模型。</p></section>
<section><h2>原能力与工程检查</h2><ul><li>原 2324 项检查与新增 29 项全部通过，无跳过或阈值修改。测试覆盖无深度、深度恢复、深度丢失、旧观测过期、实例切换及地图拒绝条件。</li><li>197 次原洗手架观测仍在 1404／1409 两帧一致后，于 1409 更新目标；注入旧裁切参考的探针也保持该结果。</li><li>14 项入口与来源检查通过，492 份候选来源匹配；Sim 6.2 离线组成 26 层、923 prim、缺失资产 0。</li><li>1257 项原登记／来源／历史产物指纹保持；累计导航与 SAM 仍为 81／18838。</li></ul></section>
<section><h2>入口与证据</h2><p><a href="../../candidates/rgbd-v4-target-centered-v19/README.md">v19 说明及入口</a> · <a href="engineering_01/engineering_gate.json">完整工程回执</a> · <a href="range_observation_replay.json">远处目标回放</a> · <a href="observation_replay.json">洗手架更新回放</a> · <a href="causal_route_probes.json">两时刻因果地图探针</a> · <a href="integration_validation.json">入口与保留核验</a> · <a href="../../../classroom_scene/evaluations/kitchen20_sim62_transfer12_v18_20261116_v1/index.html">原 v18 失败录像及诊断</a></p>
<details><summary>开发诊断记录与范围</summary><p>早期离线探针用原始候选配置替换了运行派生配置，遗漏原起点通行证书及两项派生证据设置，导致错误的地图阻塞结论。这些失败记录保留，但不能用来解释实际运行。最终探针完整保留原运行的派生设置，仅替换三个候选修订字段；没有增加通行权限，也没有启动新导航。</p><p><a href="audit_tooling_attempts.json">诊断工具修正记录</a> · <a href="route_probe_attempt_01/causal_route_probe.json">首次探针</a> · <a href="route_probe_attempt_02/causal_route_probe.json">回退分支探针</a> · <a href="delivery_receipt.json">交付回执</a></p></details></section></main></html>'''
(OUT/'index.html').write_text(page.replace('PROBE_ROWS',probe_rows).replace('ROWS',rows))
print('v19 implementation report generated')
