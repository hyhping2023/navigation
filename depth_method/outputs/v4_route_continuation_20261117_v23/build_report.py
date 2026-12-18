"""Self-contained repair evidence, with the unchanged original v22 video."""
import base64,hashlib,json,re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
O=Path(__file__).resolve().parent;R=O.parents[2]
RUN=R/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v22_20261117_v1';CASE=RUN/'runs/kitchen20_12'
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 evidence=read(O/'current_state_probes.json');probes=evidence['probes']
 for name in ['current_state_probes.json','implementation_validation.json','integration_validation.json','native_loop_validation.json']:
  assert read(O/name)['passed'],name
 rows=list(map(json.loads,(CASE/'decisions.jsonl').open()));images=[];media={}
 for seq in [975,1005]:
  pr=probes[str(seq)];new=np.asarray(pr['path']);mapfile=CASE/'maps'/f'{seq:06d}.npz'
  with np.load(mapfile) as a:
   origin=a['origin'];res=float(a['resolution']);pose=a['pose'];radius=float(a['v3_circle_radius_m'])
   state=np.where(a['single_occupied'],2,np.where(a['single_free'],0,1))
   fig,ax=plt.subplots(figsize=(9,5.8));end=origin+np.array(state.shape)*res
   ax.imshow(state.T,origin='lower',extent=[origin[0],end[0],origin[1],end[1]],cmap=ListedColormap(['#f0f6f7','#b7c1cc','#4b5764']),vmin=0,vmax=2,interpolation='nearest')
   old=np.asarray(rows[875 if seq==975 else seq]['v3']['transit_path'])
   ax.plot(old[:,0],old[:,1],color='#bc3448',lw=2,label='v22 recorded planned route')
   ax.plot(new[:,0],new[:,1],'o--',color='#007b79',lw=2,label='v23 proposal (NOT executed)')
   failed=np.asarray(rows[880]['estimated_pose_se2']);ax.scatter(*failed[:2],color='#bc3448',marker='x',s=90,label='v22 first blocked estimate')
   ax.add_patch(plt.Circle(failed[:2],radius,color='#bc3448',fill=False,alpha=.55))
   ax.scatter(*pose[:2],color='#1d61a8',s=65,label='Recorded current estimate')
   ax.scatter(*new[-1],marker='*',color='#d08b16',s=160,label='Same formal destination')
   ax.set(xlim=(2.1,3.65),ylim=(1.5,2.95),xlabel='Estimated map x (m)',ylabel='Estimated map y (m)',title=f'Original causal map at {seq/10:.1f} s | static component comparison')
   ax.set_aspect('equal');ax.grid(alpha=.2);ax.legend(fontsize=9,loc='upper right');fig.tight_layout()
   imagefile=O/f'route_{seq}.png';fig.savefig(imagefile,dpi=140);plt.close(fig)
  images.append('<figure id="route'+str(seq)+'" '+('hidden' if seq==1005 else '')+'><img alt="原地图上的原路径与未执行候选路径" src="data:image/png;base64,'+base64.b64encode(imagefile.read_bytes()).decode()+'"><figcaption>'+str(seq/10)+' 秒原始地图；红色是原规划及第一次受阻位置，绿色虚线是本轮未执行的候选路线。星号为同一正式目标。</figcaption></figure>')
  media[str(mapfile.relative_to(R))]=sha(mapfile)
 oldtag=re.search(r'<video\b[\s\S]*?</video>',(RUN/'index.html').read_text()).group()
 video=re.sub(r'\s+id="[^"]*"','',oldtag,count=1).replace('<video ','<video id="oldVideo" ',1)
 media[str((RUN/'index.html').relative_to(R))]=sha(RUN/'index.html')
 g=read(O/'engineering_01/engineering_gate.json');loc=evidence['localization_regressions']
 proofrows=''.join('<tr><td>'+str(q['time_s'])+' 秒</td><td>'+q['recorded_status']+'</td><td>'+('路线可用，原定位停稳参考尚未就绪；实际保持零指令' if q.get('pivot_reference_wait') else str(q.get('status','规划与运动认证通过')) )+'</td><td><code>'+str(q.get('command'))+'</code>'+('（跟踪提案；定位门要求 [0, 0]）' if q.get('pivot_reference_wait') else '')+'</td></tr>' for q in [probes[str(i)] for i in [799,909,975,1005,1028]])
 localrows=''.join(f'<tr><td>{q["sequence"]/10:.1f} 秒</td><td>{q["estimated_step_m"]*100:.2f} cm</td><td>{q["actual_step_m"]*100:.2f} cm</td><td>{q["encoder_step_m"]*100:.2f} cm</td></tr>' for q in loc)
 doc='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>v23 路径跟踪与脱困续接修复</title><style>
body{margin:0;background:#eef3f7;color:#163047;font:16px/1.8 system-ui,sans-serif}main{max-width:1100px;margin:auto;padding:28px}article{background:white;border:1px solid #d5e0e8;border-radius:14px;padding:24px;margin:20px 0}h1{line-height:1.4;font-size:31px}h2{font-size:23px}.lead{color:#08786c;font-weight:700}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.cards div{background:#eaf3fb;padding:16px;border-radius:8px}.cards b{font-size:26px;display:block}.note{background:#fff1d8;padding:14px;border-radius:8px}img,video{width:100%;display:block}figure{margin:16px 0}figcaption{font-size:14px;color:#4b6477}table{width:100%;border-collapse:collapse;table-layout:fixed}th,td{text-align:left;border-bottom:1px solid #d6e0e8;padding:10px;vertical-align:top;overflow-wrap:anywhere}a{color:#1467ac}a,code{overflow-wrap:anywhere}button{font:inherit;border:1px solid #a7c6d8;background:#eaf3fb;padding:8px 14px;border-radius:6px;cursor:pointer}button[aria-pressed=true]{background:#126e72;color:white}summary{cursor:pointer}details{background:#f1f5f8;padding:16px}@media(max-width:650px){main{padding:12px}article{padding:14px}.cards{grid-template-columns:1fr}h1{font-size:25px}th,td{font-size:13px;padding:6px}}
</style><main><p class="lead">独立候选 v23 · 默认最终版保持 v17</p><h1>退出来以后，接上一条有余量的路线</h1><p>本次修复 v22 洗手架段“贴近障碍停止 → 倒车脱困 → 回到相近卡点”的循环，集中修改选路、路径跟踪和恢复衔接。</p>
<article><div class="cards"><div><b>@@GATE@@</b>完整工程检查<br>原 2469＋新增 28</div><div><b>1060 帧</b>原 v22 因果地图重建<br>原 878 个非零指令及全部提前制动复核</div><div><b>0 次新导航</b>0 次模型调用<br>累计保持 84／19426</div></div><p class="note">这是修复实现与存档验证报告。v23 尚未执行新的闭环；绿色路线与候选指令均未执行，后续旧画面不能作为新动作的结果。</p></article>
<article><h2>修改范围</h2><table id="changes"><thead><tr><th>问题</th><th>实现</th><th>验证</th></tr></thead><tbody>
<tr><td>选路没有跟踪储备，偏离 4 cm 才重规划</td><td>复用已有 1.5 cm 储备＋2.5 mm 控制间隔覆盖，偏离复用原 1.2 cm 门。低净空连接先刹停、对准、短移，停稳后续接。</td><td>原 79.9／102.8 秒状态提前返回零指令并保留目标，不消耗恢复次数。</td></tr>
<tr><td>最后一段即使很长也直接追终点</td><td>远段跟随规划线，进入原前视距离后再收敛到有限终点。原终点容差保持。</td><td>长段横向误差纠正、终点前继续前进、到位停车、禁止越过有限终点均通过。</td></tr>
<tr><td>途中失败却封禁终点，12 秒后又解除</td><td>移除按终点计时封禁，保存带地图锚点的受阻姿态、路径及原因。每次选路都重新做当前余量认证，旧记录不制造地图障碍或通行权限。</td><td>97.5 秒仍可保留原目标并找到绕行连接；计时不放行当前受阻路线，图坐标修正后记录仍正确。</td></tr>
<tr><td>倒车只检查当前位置是否腾出空间</td><td>有正式目标时，候选脱困终点须能接续目标；实际退到位置后再次检查后续路径，停稳后交接。</td><td>无后续路的终点被拒绝；地图或目标变化时不虚报恢复成功；次数仍按实际接收器应用计。</td></tr>
</tbody></table><p>新增数值配置项 0。整机 4 cm 余量、原整机连续覆盖和全部提前制动、三次恢复预算、深度量程、地图证据、工作面观测、新鲜前缘及到位标准保持。定位融合参数未修改。</p></article>
<article><h2>同一原地图、同一正式目标的路线对照</h2><button id="show975" aria-pressed="true" onclick="showRoute(975)">97.5 秒：倒车结束</button> <button id="show1005" aria-pressed="false" onclick="showRoute(1005)">100.5 秒：原路线重选</button>@@IMAGES@@<p>两处独立状态均找到先向空旷侧走约 6 cm、再接回各自原目标的路线。连接段通过原外接圆连续检查，后续路段通过带储备的连续检查。97.5 秒定位停稳参考尚未就绪，保留原等待；100.5 秒首条候选转向通过原整机及全部提前制动。短连接尚未实际执行。</p><p>失败记录用于保留来源与重新检查，地图仍来自原 RGB-D。并未把历史路径写成真实障碍，也没有因为旧终点被封禁而移动稳定目标。</p></article>
<article><h2>独立旧状态上的返回行为</h2><table><thead><tr><th>时刻</th><th>原状态</th><th>候选行为</th><th>候选指令 [v,w]</th></tr></thead><tbody>@@PROBES@@</tbody></table><p>90.9 秒仍选择原有上限内的后退路径，整段车身检查和首条非零指令的全部提前制动通过；新增后续路认证。所有这些请求均未发送给执行器，计数为 0，不属于新导航。</p></article>
<article><h2>定位跳动仍需单独处理</h2><table><thead><tr><th>时刻</th><th>估计位移</th><th>物理位移（事后）</th><th>编码器位移</th></tr></thead><tbody>@@LOCAL@@</tbody></table><p>两次位姿跳动会放大贴障碍的风险。本次保留融合参数并将原数据加入回归证据；没有把失跟 0 帧解释成定位精度合格。物理真值仅用于事后分析，不参与候选选路、认证或控制。</p></article>
<article><h2>原 v22 完整失败录像</h2><p>原 case12 案板→洗手架，案板 67.5 秒确认到达；洗手架未达，105.9 秒恢复预算耗尽。视频保持 960×360／5 fps，左 RGB，右深度／SAM／近期与长期二维地图，直接内嵌可离线播放。视频 106.2 秒包含末帧展示。</p>@@VIDEO@@</article>
<article><h2>交付与后续运行</h2><p>511 份登记来源。显式 v23 入口和六帧原生接口检查通过；原 case12 已离线准备，RTX／Sim 6.2 PhysX、240 秒总预算、原 WFOV 保持；USD 组成 26 层／923 prim／缺失 0。14 项兼容与准入检查通过，14169 项保护文件保持。</p><p><a href="../../candidates/rgbd-v4-target-centered-v23/README.md">候选说明与入口</a> · <a href="engineering_01/engineering_gate.json">完整工程回执</a> · <a href="current_state_probes.json">因果地图、动作与定位证据</a> · <a href="implementation_validation.json">实现及保护核验</a> · <a href="integration_validation.json">兼容准入</a> · <a href="native_loop_validation.json">原生接口</a> · <a href="browser_validation.json">离线页面检查</a> · <a href="delivery_receipt.json">交付凭证</a></p><details><summary>验证边界与运行要求</summary><p>未新增导航、模型推理或执行器连接；默认 v17 和旧失败结果保持。新闭环、实际恢复续接、定位精度、实时及硬件尚未验收。下一次正式运行须重新 prepare 绑定当时最新登记和匹配的 2497 项完整工程门。独立审计需要识别 v23 的余量路线与恢复续接，不能沿用“终点黑名单到期”作为运动权限。</p><p>本次没有接入 VLM；修复的是已有确定性导航的规划与控制衔接。原目标观测与到位条件继续生效。</p></details></article></main><script>function showRoute(n){for(const i of [975,1005]){document.getElementById('route'+i).hidden=i!==n;document.getElementById('show'+i).setAttribute('aria-pressed',String(i===n));}}</script></html>'''
 replacements=dict(GATE=f'{g["passed"]} / {g["total"]}',IMAGES=''.join(images),PROBES=proofrows,LOCAL=localrows,VIDEO=video)
 doc=re.sub(r'@@([A-Z]+)@@',lambda m:replacements[m.group(1)],doc)
 (O/'index.html').write_text(doc)
 (O/'report_media.json').write_text(json.dumps(dict(passed=True,inputs_sha256=media,
  original_video_tag_sha256=hashlib.sha256(oldtag.encode()).hexdigest(),old_video_only=True,navigation_runs=0,model_calls=0,
  proposal_paths_executed=False,map_figures_use_original_snapshots=True),indent=2)+'\n')
 print(json.dumps(dict(report=str(O/'index.html'),bytes=len(doc.encode()))))
if __name__=='__main__':main()
