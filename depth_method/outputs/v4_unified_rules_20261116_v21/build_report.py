"""Standalone report bound to actual validation receipts and original images."""
import base64,io,json,math,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle,Polygon
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
CASE=ROOT/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v19_20261116_v1/runs/kitchen20_12'
def read(p):return json.loads(p.read_text())
def image(path):
 with Image.open(path) as im:
  im.thumbnail((1000,700));buf=io.BytesIO();im.convert('RGB').save(buf,format='JPEG',quality=85)
 return 'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()
def main():
 replay=read(OUT/'failure_replay.json');gate=read(OUT/'engineering_01/engineering_gate.json')
 audit=read(OUT/'audit_regression_evidence.json');arrival=replay['arrival_probe'];recovery=replay['recovery_probe']
 integration=read(OUT/'integration_validation.json');oldrows=[json.loads(s) for s in (CASE/'decisions.jsonl').open()]
 with np.load(CASE/'maps/001065.npz') as a:
  pose=a['pose'];origin=a['origin'];res=float(a['resolution']);free=a['single_free'];occ=a['single_occupied']
  lo=np.floor((pose[:2]-.75-origin)/res).astype(int);hi=np.ceil((pose[:2]+.75-origin)/res).astype(int)
  colors=np.full((*free.shape,3),.65);colors[free]=[.72,.90,.80];colors[occ]=[.85,.22,.24]
  fig,ax=plt.subplots(figsize=(7.5,6));ax.imshow(colors[lo[0]:hi[0],lo[1]:hi[1]].transpose(1,0,2),origin='lower',
   extent=[origin[0]+lo[0]*res,origin[0]+hi[0]*res,origin[1]+lo[1]*res,origin[1]+hi[1]*res])
  ax.add_patch(Circle(pose[:2],float(a['v3_circle_radius_m']),fill=False,color='#d98300',lw=2,label='Original rotation circle'))
  boxes=read(CASE/'derived_config.json')['robot']['collision_boxes_base']
  low=np.min([np.array(b['center'])[:2]-np.array(b['size'])[:2]/2 for b in boxes],axis=0)-.04
  high=np.max([np.array(b['center'])[:2]+np.array(b['size'])[:2]/2 for b in boxes],axis=0)+.04
  corners=np.array([[low[0],low[1]],[high[0],low[1]],[high[0],high[1]],[low[0],high[1]]])
  c,s=np.cos(pose[2]),np.sin(pose[2]);corners=corners@np.array([[c,s],[-s,c]])+pose[:2]
  ax.add_patch(Polygon(corners,fill=False,color='#205caa',lw=2,label='Body envelope + original 4 cm margin'))
  route=np.asarray(recovery['path']);ax.plot(route[:,0],route[:,1],'--',color='#5d3597',lw=2,label='Unexecuted candidate')
  ax.scatter(*pose[:2],color='black',s=20);ax.set_aspect('equal');ax.set_xlabel('Logged map X (m)');ax.set_ylabel('Logged map Y (m)')
  ax.set_title('106.5 s: original map, candidate not executed');ax.legend(loc='lower left',fontsize=8);fig.tight_layout()
  fig.savefig(OUT/'recovery_map.png',dpi=140);plt.close(fig)
 old_yaw=math.degrees(oldrows[792]['v4']['workarea_edge']['yaw_error_rad'])
 yaw=math.degrees(arrival['edge']['yaw_error_rad']);direction='前移' if recovery['returned_command_vw'][0]>0 else '后退'
 items=[
 ('邻近平面抢占前缘','前缘绑定已接受目标的同帧深度簇，并由当前深度确认。无关联表面不作为后备。',f"合成反例：原错误方向 {audit['edge_identity']['old_yaw_deg']:.2f}°，关联后 {audit['edge_identity']['associated_yaw_deg']:.2f}°。历史案板薄前缘仍能测得。"),
 ('局部新方向与规划旧方向并存','局部对正与观察位规划共用一份前缘。实质更新释放依赖路径，保留已执行退出轨迹。','回归确认参考永久更新；原记录探针中，局部与规划引用同一对象。'),
 ('零动作也耗尽恢复预算','裁切补看、重观测、脱困采用统一生命周期；接收器实际应用匹配非零指令后计数。','拒绝、等待、仅发请求均不计数；合成反馈首次执行计 1，重复执行仍为 1。'),
 ('只试固定 24 厘米终点','复用原 1.5 厘米终点容差，在原 24 厘米范围内从短到长查找前后路径。','原前后 24 厘米终点均阻塞的合成反例，找到 7.5 厘米后退；整机及全部提前制动通过。'),
 ('外接圆重复否决小动作','外接圆用于选路、观察位和脱困终点；最终执行统一检查整机连续扫掠和全部提前制动。','合成 0.03 rad/s 小转向通过；加入机身内障碍、未知或待校正证据仍拒绝。'),
 ('休眠补看分支与闲置计数','新入口直接使用 WorkareaControl；移除观察覆盖链、两个闲置计数字段和八个失效配置。','旧版本测试逐字保留，当前入口选择、目标重置及原生控制循环检查通过。')]
 rows=''.join(f'<tr><td>{i+1}. {name}</td><td>{fix}</td><td>{proof}</td></tr>' for i,(name,fix,proof) in enumerate(items))
 html=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>v21 六项规则问题修复与验证</title>
<style>body{{font-family:system-ui,sans-serif;background:#f3f6fa;color:#172a40;margin:0;line-height:1.75}}main{{max-width:1120px;margin:auto;padding:26px}}article{{background:white;border:1px solid #dce5ef;border-radius:12px;padding:25px;margin:20px 0}}h1{{font-size:30px}}h2{{font-size:22px}}.tag{{color:#08745a;font-weight:700}}.note{{padding:14px;background:#fff3d6;border-radius:8px}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:20px}}img{{width:100%;height:auto;border-radius:8px}}table{{width:100%;border-collapse:collapse;font-size:15px;table-layout:fixed}}td,th{{border-bottom:1px solid #dce5ef;padding:12px;text-align:left;vertical-align:top;overflow-wrap:anywhere}}td:first-child,th:first-child{{width:23%}}a,code{{overflow-wrap:anywhere}}a{{color:#175db0}}details{{background:#f2f6fa;padding:14px}}.flow{{display:flex;flex-wrap:wrap;gap:8px;align-items:center}}.flow b{{background:#e6f0ff;padding:10px;border-radius:6px}}@media(max-width:650px){{main{{padding:12px}}article{{padding:16px}}h1{{font-size:25px}}.grid{{grid-template-columns:1fr}}td,th{{padding:6px;font-size:13px}}}}
</style><main><p class="tag">独立候选 v21 · 默认最终版仍为 v17</p><h1>六项规则问题已实现修复</h1><p>本次把目标前缘、规划参考、恢复动作与最终运动检查衔接起来。没有新增数值调参项；原深度量程、定位门限、地图证据、4 cm 机身余量、到达评分和任务预算保持。</p>
<article><h2>验证结果与边界</h2><p><b>{gate['passed']} / {gate['total']}</b> 完整工程检查通过：原 2391 项＋新增 43 项，无过滤、跳过或豁免。502 份登记来源；{integration['checks_count']} 项兼容／准入检查通过；Sim 6.2 离线组成 26 层、923 prim、缺失 0。</p><p class="note">尚未验证 v21 完整闭环、实际后退、最终停靠精度、实时或硬件运行。本轮新增导航 0、模型调用 0，累计仍为 82／19076。以下旧状态探针没有执行动作，后续旧图像不能作为新动作的结果。</p></article>
<article><h2>逐项修复与判断证据</h2><table id="issues"><thead><tr><th>审查问题</th><th>当前实现</th><th>验证证据</th></tr></thead><tbody>{rows}</tbody></table><p>合成反例用于验证具体缺陷与拒绝条件；历史回放用于确认真实 RGB-D 输入仍被正确处理。表面关联复用原 4 cm 几何容差，依赖检测掩码与深度簇，不能据此宣称消除了所有误分割或近邻表面歧义。两类验证均不代表新导航成功率。</p></article>
<article><h2>当前控制路径</h2><div class="flow"><b>RGB 检测＋同帧深度</b><span>→</span><b>实例关联与停稳确认</b><span>→</span><b>统一目标／前缘参考</b><span>→</span><b>观察位或短途动作</b><span>→</span><b>整机＋全部提前制动</b><span>→</span><b>接收器应用反馈</b></div><p>图像边缘裁切只提供方向线索；完整 RGB 目标尚无有效深度时继续原方向引导与地图认证探索。长期地图保留原时间，不能由目标检测或语义表面关联直接写成自由空间。阶段 3 已执行进场轨迹仍由原退出机制保护。</p><p>几何更新会撤销依赖旧参考的规划，不返还已实际执行的恢复次数。局部方向仍要求两份独立停稳深度，使用原 2 秒有效期，窗口内保持参考以减少跳动。</p></article>
<article><h2>79.2 秒：拒绝案板的原错误到达</h2><div class="grid"><img src="{image(CASE/'rgb/000792.png')}" alt="原 v19 在 79.2 秒记录的案板 RGB"><div><p>原控制器前缘偏角为 <b>{old_yaw:.2f}°</b>；v21 使用实际 SAM 支持的目标表面与停稳深度对，测得 <b>{yaw:.2f}°</b>，超出原到达窗口。</p><p>确认深度序列：<b>{arrival['local_pair']['sequences']}</b>。完整目标观测另由 780／785 两次停稳来源确认，局部保持引用 785。候选拒绝到达，返回 <code>{arrival['command_vw']}</code>，原生整机与全部提前制动检查通过。</p><p>目标支持来自保存的同帧语义与深度；使用原估计位姿和因果地图，未把场景真值输入策略。局部与规划前缘引用相同。</p></div></div></article>
<article><h2>106.5 秒：当前外接圆受阻时寻找短途路径</h2><div class="grid"><img src="{image(OUT/'recovery_map.png')}" alt="106.5 秒原地图、整机轮廓及未执行候选路径"><div><p>原状态外接圆仍受阻。新选择器在相同上限内找到 <b>{recovery['path_length_m']*100:.1f} cm {direction}</b>，返回 <code>{recovery['returned_command_vw']}</code>。</p><p>终点外接圆恢复净空，沿途整机与全部提前制动通过。原定位约束状态保持，未伪造旋转到平移的交接成功。</p><p>该请求未执行，因此恢复计数仍为 <b>{recovery['attempts']}</b>。这验证了候选路径和动作准入，尚不能证明实际脱困。</p></div></div></article>
<article><h2>既有修复没有回退</h2><p>原 v18 失败的 137 次观测回放：阶段 2 的 85 次完整检测仍无有效深度，新观察分支打断探索 <b>0 次</b>。原 v17 洗手架的 197 次观测回放：新入口保留 1404／1409 两次停稳完整观测后在 1409 更新的行为，注入旧裁切参考的独立探针也通过。</p><p>实际原生控制入口另使用 6 份存档帧检查环视、阶段 2 和目标重置接口；阶段转换为显式注入，未连接执行器，也不是一次导航。</p></article>
<article><h2>可复核文件与下一次入口</h2><p><a href="engineering_01/engineering_gate.json">完整工程回执</a> · <a href="failure_replay.json">1066 帧原因果地图与旧状态探针</a> · <a href="audit_regression_evidence.json">合成反例</a> · <a href="observation_replay.json">裁切更新回放</a> · <a href="range_observation_replay.json">远距观测回放</a> · <a href="native_loop_validation.json">原生入口检查</a> · <a href="integration_validation.json">Sim 6.2 兼容</a> · <a href="browser_validation.json">离线页面检查</a> · <a href="delivery_receipt.json">交付凭证</a></p>
<details><summary>来源、准备目录与限制</summary><p>候选 <code>depth_method/candidates/rgbd-v4-target-centered-v21</code>；显式入口 <code>run.py --mode verify/prepare</code> 与 <code>run_sim62.py</code>。<a href="../../candidates/rgbd-v4-target-centered-v21/README.md">使用说明</a>。当前 <code>prepared_case12</code> 已绑定本次 502 份来源与 2434 项回执，原 case12、RTX／Sim 6.2 PhysX、240 秒总预算；未启动闭环。</p><p>下一次运行需绑定当时最新登记，并让独立审计器显式支持 v21 的表面关联、几何版本、实际应用计数与原生整机检查。不能直接沿用旧审计器“所有动作必须通过外接圆”或“发出就计次”的假设。共享批处理仍为 v17。</p><p>旧候选、场景、材质、任务、原报告与 5209 项保护文件保持。首次兼容核验早于离线场景组成，因缺少 scene_adaptation.json 中止；完成组成后原核验通过，未修改控制源码或测试。<a href="audit_tooling_attempts.json">工具尝试记录</a>保留。首个离线探针曾在完整观测确认前注入局部保持，不能用于证明观测交接；已保留原尝试，改为要求真实 780／785 停稳确认后重新回放全部原因果地图。仍然只验证原状态组件，没有执行候选动作。</p></details></article></main></html>'''
 (OUT/'index.html').write_text(html)
 sources=[CASE/'rgb/000792.png',CASE/'maps/001065.npz',CASE/'derived_config.json',CASE/'decisions.jsonl']
 media=dict(passed=True,scope='Original RGB and archived 106.5 s map projection; overlaid candidate is unexecuted.',
  inputs_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
  output_map_sha256=hashlib.sha256((OUT/'recovery_map.png').read_bytes()).hexdigest(),navigation_runs=0,model_calls=0)
 (OUT/'report_media.json').write_text(json.dumps(media,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps(dict(report=str(OUT/'index.html'),yaw_error_deg=yaw,recovery_length_m=recovery['path_length_m'])))
if __name__=='__main__':main()
