"""Small offline implementation report; no new navigation footage or scores."""
import html
import json
from pathlib import Path

OUT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
gate=read(OUT/'engineering_02/engineering_gate.json')
replay=read(OUT/'observation_replay.json')
integration=read(OUT/'integration_validation.json')
assert gate['all_checks_passed'] and replay['passed'] and integration['passed']
selected=[next(r for r in replay['details'] if r['sequence']==i) for i in (804,1404,1409)]
labels={'cropped_target_bearing_only':'裁切，仅保留方向',
    'same_instance_stopped_view_consensus_pending':'等待第二次一致完整观测',
    'stopped_complete_pair_committed':'提交完整几何，更新目标',
    'no_same_instance_metric_measurement':'实例关联拒绝'}
rows=[]
for r in selected:
    old=r['v17'];new=r['v18_fresh']
    old_label='接受裁切几何' if old['accepted'] else labels.get(old['association']['reason'],old['association']['reason'])
    new_label=labels[new['association']['reason']]
    center='未建立' if new['center'] is None else f"({new['center'][0]:.4f}, {new['center'][1]:.4f}) m"
    rows.append(f"<tr><td>{r['time_s']:.1f} s</td><td>{old_label}</td><td>{new_label}</td><td>{center}</td></tr>")
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>v18 实现与验证 · 裁切目标更新及阶段 2 后退</title><style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f9;color:#182435;font:16px/1.8 system-ui,sans-serif}main{max-width:1050px;margin:auto;padding:30px 22px 60px}h1{font-size:30px;line-height:1.4}h2{font-size:22px;margin:0 0 12px}section{background:white;border:1px solid #dce2e9;border-radius:12px;padding:24px;margin-top:22px}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}.cards div{padding:18px;background:#eaf4ef;border-radius:10px}.cards strong{display:block;font-size:27px;color:#196347}a{color:#155ea6}table{border-collapse:collapse;width:100%;min-width:650px}td,th{text-align:left;padding:13px;border-bottom:1px solid #dce2e9}.scroll{overflow:auto}small,.note{color:#526174}.flow{display:flex;gap:12px;flex-wrap:wrap}.flow span{padding:10px 14px;background:#edf2fa;border-radius:8px}code{overflow-wrap:anywhere}li{margin:8px 0}@media(max-width:600px){main{padding:18px 14px}.cards{grid-template-columns:1fr}h1{font-size:25px}section{padding:18px}}
</style><main><small>2026-11-16 · rgbd-v4-target-centered-dev-v18 · 独立候选版</small>
<h1>目标可以更新，调整姿态可以后退</h1><p>实现复用现有容差、动作幅度、恢复预算和地图时效。最终版 v17、原场景及历史结果保持。</p>
<div class="cards"><div><strong>2324 / 2324</strong>完整工程回归通过</div><div><strong>0</strong>新增数值配置项</div><div><strong>197</strong>真实存档观测回放</div></div>
<section><h2>实现的三个变化</h2><ol><li><b>裁切只提供方向。</b>检测接近上下左右任一边缘时，不固定正式几何；复用小角度转向或短距离后退补看。</li><li><b>停稳、看全再更新。</b>两次一致完整观测后提交目标；一个停稳窗口只提交一次。实质几何变化同时撤销旧观察位、前缘及待执行恢复动作，保留已消耗的恢复预算。</li><li><b>阶段 2 短距离倒车与长期地图接通。</b>沿用原来的整机包围体、4 厘米余量、定位交接和全部提前制动检查；运动检查与规划查询同一份带原始时间的地图证据。</li></ol>
<div class="flow"><span>裁切 → 方向线索</span><span>小幅补看</span><span>停稳完整观测 × 2</span><span>目标与观察位重新规划</span></div></section>
<section><h2>原 case12 观测发生了什么变化</h2><p>按原始时间顺序回放同帧 RGB-D、已保存的 SAM 和估计位姿。旧版仍只接受 80.4 秒的裁切目标，新版在 140.4／140.9 秒的一致完整观测后建立目标。</p><div class="scroll"><table><thead><tr><th>原录像时间</th><th>v17 跟踪器</th><th>v18 跟踪器</th><th>v18 目标 XY</th></tr></thead><tbody>ROWS</tbody></table></div>
<p>另一次探针先注入旧的裁切参考，也在 140.9 秒成功更新；无需放宽原 40 厘米完整实例关联阈值。后续完整参考继续执行实例关联，阶段 3 已提交的进场参考保持。</p><p class="note">这是观测更新模块的离线验证。新策略会改变后续路线和画面，因此不能用原轨迹回放推断完整闭环成功率。</p></section>
<section><h2>验证范围</h2><ul><li>原 2284 项检查与新增 40 项全部通过，无过滤、跳过或同步豁免。</li><li>后退检查覆盖已知空地、后方新障碍、未知格、过期证据、待修正地图及定位交接。</li><li>14 项入口／兼容检查通过；新入口拒绝旧版工程回执，v17 原入口仍只接受 v17。</li><li>Sim 6.2 中离线组成通过：26 层、923 个 prim、缺失资产 0。仅准备 case12，未启动相机或物理闭环。</li><li>100 项受保护产物与 485 份 v17 来源指纹保持。本轮新增导航 0、模型调用 0；累计仍为 80／18701。</li></ul><p><b>尚未验证：</b>v18 的完整闭环成功、调整速度和最终到位精度。已准备原初态、原 240 秒预算的 case12，用于下一次实际验证。</p></section>
<section><h2>代码与凭证</h2><p><a href="../../candidates/rgbd-v4-target-centered-v18/README.md">候选说明与入口</a> · <a href="engineering_02/engineering_gate.json">完整工程回执</a> · <a href="observation_replay.json">197 次观测回放</a> · <a href="integration_validation.json">入口与保留核验</a> · <a href="../../../classroom_scene/evaluations/kitchen20_sim62_transfer12_evidence_20261116_v1/index.html">此前三项问题证据与原视频</a></p>
<details><summary>开发检查记录</summary><p>初期测试修正了测试辅助调用、底层阶段 2 后退接入及长期地图查询不一致。首次工程归档因复制时展开共享依赖链接而终止，已修正候选副本并保留记录；随后完整检查通过。原有测试及阈值未修改。</p><p><a href="registration_attempt_01.json">归档修正记录</a> · <a href="delivery_receipt.json">交付回执</a></p></details></section></main></html>'''
(OUT/'index.html').write_text(page.replace('ROWS',''.join(rows)))
print('implementation report generated')
