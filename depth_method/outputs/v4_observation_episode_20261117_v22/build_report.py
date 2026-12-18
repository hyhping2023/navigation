"""Standalone evidence report; all displayed navigation remains the original v21 run."""
from pathlib import Path
import base64,hashlib,json,math,re
O=Path(__file__).resolve().parent;R=O.parents[2];RUN=R/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v21_20261117_v1';CASE=RUN/'runs/kitchen20_12'
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 gate=read(O/'engineering_01/engineering_gate.json');replay=read(O/'current_observation_replay.json');probes=read(O/'current_state_probes.json')['probes'];old=read(O/'failure_replay.json');integration=read(O/'integration_validation.json')
 assert all(read(O/n)['passed'] for n in ['current_observation_replay.json','current_state_probes.json','failure_replay.json','observation_replay.json','range_observation_replay.json','native_loop_validation.json','integration_validation.json'])
 rows={x['sequence']:x for x in replay['details']};pair=rows[650]['v22']['association']['confirmation_sequences'];front=probes['fresh_front'];yaw=math.degrees(front['edge']['yaw_error_rad'])
 illustrations=[];media={}
 for seq in [595,645]:
  p=CASE/'rgb'/f'{seq:06d}.png';media[str(p.relative_to(R))]=sha(p);d=rows[seq]['v22']['latest']
  image='data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()
  def rect(bounds,color):
   x,y,x1,y1=bounds;return f'<rect x="{x}" y="{y}" width="{x1-x+1}" height="{y1-y+1}" fill="none" stroke="{color}" stroke-width="5"/>'
  illustrations.append(f'<figure id="frame{seq}" class="scene" {"hidden" if seq==645 else ""}><div class="picture"><img src="{image}" alt="原 v21 在 {seq/10:.1f} 秒的 RGB"><svg viewBox="0 0 1280 720" aria-label="原掩码与工作面范围">{rect(d["raw_bounds"],"#ff765f")}{rect(d["bounds"],"#5fffad")}</svg></div><figcaption>{seq/10:.1f} 秒 · 原实例 X={d["raw_bounds"][0]}～{d["raw_bounds"][2]}（红），工作面 X={d["bounds"][0]}～{d["bounds"][2]}（绿）。{"工作面确实贴边：继续拒绝几何提交。" if seq==595 else "把手贴边、工作面完整：此前完整范围仍覆盖，当前深度与原实例关联通过。"}</figcaption></figure>')
 video=re.search(r'<video\b[\s\S]*?</video>',(RUN/'index.html').read_text()).group()
 video=video.replace('<video ','<video id="oldVideo" ')
 doc='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>v22 连续补看修复与证据</title>
<style>body{margin:0;background:#f3f6fa;color:#183047;font:16px/1.8 system-ui,sans-serif}main{max-width:1080px;margin:auto;padding:28px}article{background:#fff;border:1px solid #dce5ef;border-radius:14px;padding:24px;margin:20px 0}h1{font-size:32px;line-height:1.35}h2{font-size:23px}.lead{color:#087960;font-weight:700}.note{padding:14px;background:#fff0d3;border-radius:8px}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.cards div{padding:16px;background:#eaf3ff;border-radius:9px}.cards b{display:block;font-size:25px}.flow{display:flex;flex-wrap:wrap;align-items:center;gap:8px}.flow b{padding:10px;background:#eaf3ff;border-radius:7px}table{border-collapse:collapse;width:100%;table-layout:fixed}td,th{border-bottom:1px solid #dce5ef;padding:12px;text-align:left;vertical-align:top;overflow-wrap:anywhere}a{color:#175fac}a,code{overflow-wrap:anywhere}button{font:inherit;cursor:pointer;padding:8px 14px;background:#eaf3ff;border:1px solid #b9d4f5;border-radius:7px;margin:4px}button[aria-pressed=true]{background:#165fb5;color:white}.picture{position:relative}.picture img{width:100%;display:block}.picture svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}figure{margin:16px 0}figcaption{font-size:14px}video{width:100%;background:#111;border-radius:8px}details{background:#f2f6fa;padding:16px}summary{cursor:pointer}.muted{color:#52697d}@media(max-width:650px){main{padding:12px}article{padding:16px}h1{font-size:25px}.cards{grid-template-columns:1fr}.cards b{font-size:22px}td,th{padding:6px;font-size:13px}}
</style><main><p class="lead">独立候选 v22 · 默认最终版仍为 v17</p><h1>让补看完成一次完整观察</h1><p>本次修复 v21 在案板前反复小转向、耗尽恢复预算的问题：统一工作面观测，合并连续补看，并补齐观察位置、朝向与新鲜几何的交接。</p>
<article><div class="cards"><div><b>2469 / 2469</b>完整工程检查通过<br>原 2434＋新增 35</div><div><b>65.0 秒</b>旧帧模块回放中<br>重新确认当前案板几何</div><div><b>0 次新导航</b>0 次模型调用<br>累计仍为 83 / 19213</div></div><p class="note">这是修复实现与离线验证报告。v22 尚未执行新的完整闭环，不能据此宣称已经停正或完成案板→洗手架。下面的视频全部来自原 v21 失败运行。</p></article>
<article><h2>改了什么</h2><table id="issues"><thead><tr><th>原阻塞</th><th>本次修改</th><th>保持的条件</th></tr></thead><tbody>
<tr><td>把手裁切阻止工作面更新</td><td>裁切、目标中心与表面证据采用同一工作面；若原实例裁切，还须由此前完整观测的范围核对，裁切记录不能缩小这个参考。</td><td>真实工作面裁切仍拒绝；原深度点数、实例关联与两次停稳一致确认保持。</td></tr>
<tr><td>每转约 9° 就消耗一次补看</td><td>一次连续补看只在首次实际应用非零指令时计一次；观察位计划朝向纳入同一操作。达到朝向但视野未恢复，明确记为未解决。</td><td>角速度 0.2 rad/s、三次恢复上限保持；复用原 24 秒局部操作上限，普通重观测仍为 3 秒。</td></tr>
<tr><td>等前缘时无法更新目标；冷却期间又重规划 1 mm</td><td>停稳即可开放观测窗口；观察位置已到达后，几何刷新清除旧规划并继续就地观察；恢复冷却期间保持停车。</td><td>最终进场与到达仍需要两份独立停稳深度和原 2 秒前缘时效，计划朝向没有到达权限。</td></tr>
</tbody></table><p>新增数值配置项 0。深度量程、定位门限、长期地图原时间、4 cm 机身余量、原整机连续覆盖与全部提前制动、到达评分和任务预算保持。</p></article>
<article><h2>工作面裁切与把手裁切，分别处理</h2><p>切换原始画面，红框表示原实例掩码范围，绿框表示已有算法提取的工作面范围。图像本身未修改；框线在页面上叠加。</p><button id="show595" aria-pressed="true" onclick="showFrame(595)">59.5 秒：工作面裁切</button><button id="show645" aria-pressed="false" onclick="showFrame(645)">64.5 秒：仅把手贴边</button>@@ILLUSTRATIONS@@
<p>137 次同帧 RGB-D／SAM 模块回放：v21 只在 355、530 帧确认；v22 增加 650 帧确认，使用真实停稳来源 <b>@@PAIR@@</b>。这次中心变化未超过原 4 cm 实质更新阈值，保留稳定区域，但刷新当前测量与身份时间。54.5 秒后的 10 次有效工作面观测恢复了表面证据。</p><p class="muted">历史完整范围只作额外一致性检查，不产生深度或自由地图。它依赖先前分割、标定与估计位姿，仍可能受误分割和定位误差影响；本轮不能证明所有裁切形状都可可靠处理。</p></article>
<article><h2>同一批旧状态上的动作检查</h2><table><thead><tr><th>旧状态</th><th>v22 返回与实测输入证据</th></tr></thead><tbody>
<tr><td>59.7～59.9 秒：观察位置已到，仍差约 45.5°</td><td>59.7 秒保留原定位停稳等待；59.9 秒定位参考就绪后，选择一次连续补看，指向原计划 57.61°，返回 <code>@@TURN@@</code>，通过该旧状态的原生整机与全部提前制动。请求未执行，计次仍为 0。</td></tr>
<tr><td>65.2 秒：工作面证据已恢复</td><td>当前前缘使用停稳深度对 <b>@@FRONTPAIR@@</b>，剩余偏角 <b>@@YAW@@°</b>。仍不授权到达；返回 <code>@@ALIGN@@</code> 继续对正，并通过整机与全部提前制动。</td></tr>
<tr><td>67.7 秒：恢复冷却尚未结束</td><td>返回 <code>[0, 0]</code> 保持等待，原先 <code>[0, -0.4]</code> 的毫米级目标重规划不再穿过等待分支。</td></tr>
</tbody></table><p class="note">这几项检查使用各自原时刻及之前的因果地图，是独立旧状态组件检查。没有执行这些新动作；65.2 秒旧画面不能写成59.9 秒新动作带来的结果。</p></article>
<article><h2>观察与到达的衔接</h2><div class="flow"><b>到观察位置</b>→<b>保留计划朝向补看</b>→<b>停车确认工作面</b>→<b>测量当前前缘</b>→<b>继续对正／进场</b></div><p>补看过程可以连续转动，但每个指令仍走原运动认证。计划朝向只提供看向哪里的线索；到达判定使用新鲜的真实深度前缘。几何发生实质变化时撤销依赖旧参考的计划，不返还已经实际执行的恢复次数。</p></article>
<article><h2>原 v21 失败录像，保留深度与二维地图</h2><p>原运行 68.3 秒以恢复预算耗尽结束，案板与洗手架均未完成。960×360、5 fps，左 RGB，右深度／SAM／近期与长期二维地图；录像直接内嵌，文件离线可播放。末帧显示使视频时长为 68.6 秒。</p>@@VIDEO@@</article>
<article><h2>已有修复回归与运行准备</h2><p>原 v17 洗手架的 197 次观测仍在 1404／1409 两次停稳来源后更新。原 v18 远距离的 137 次观测中，85 次完整 RGB 检测仍无有效深度，新分支打断探索 0 次。</p><p>原 v19 79.2 秒错误到达继续被拒绝；106.5 秒原受阻状态仍能选出经认证的短途前移。两项同样只是旧状态组件检查。六帧原生控制接口检查覆盖环视、阶段 2 和目标重置，没有连接执行器。</p><p>506 份登记来源，2469 项完整工程门；14 项兼容／准入检查通过。已准备原 case12，RTX／Sim 6.2 PhysX、240 秒总预算；离线 USD 组成 26 层、923 prim、缺失 0。5929 项保护文件保持，旧报告、结果、场景和材质没有改写。</p></article>
<article><h2>核验文件</h2><p><a href="engineering_01/engineering_gate.json">完整工程回执</a> · <a href="current_observation_replay.json">本轮 137 次观测回放</a> · <a href="current_state_probes.json">678 帧因果地图与独立状态检查</a> · <a href="failure_replay.json">旧 v19 回归</a> · <a href="observation_replay.json">洗手架更新回归</a> · <a href="range_observation_replay.json">远距离回归</a> · <a href="native_loop_validation.json">原生接口检查</a> · <a href="integration_validation.json">Sim 6.2 兼容</a> · <a href="browser_validation.json">离线页面检查</a> · <a href="delivery_receipt.json">交付凭证</a></p><details><summary>实现入口、尝试记录与验证边界</summary><p><a href="../../candidates/rgbd-v4-target-centered-v22/README.md">候选说明及入口</a>。显式 <code>run.py --mode verify/prepare</code> 和 <code>run_sim62.py</code> 已接通。下一次实际运行需绑定最新登记、506 份来源和完整门；审计器须支持 v22 的工作面完整祖先与连续补看，不能继续将每段 0.22 rad 视为一次恢复。</p><p>初次新增测试中两处测试输入错误已修正并保留失败；第一轮观测回放只修裁切仍无法停稳提交，补齐观测窗口后重新验证；离线组成第一次命令写错环境文件名，改用实际已有文件后通过；首个旧状态检查还错误期待 59.7 秒立刻转向，实际定位参考尚未就绪，已保留此等待结果并单独核对 59.9 秒就绪状态。见 <a href="audit_tooling_attempts.json">尝试记录</a>。原测试逐字不变，无过滤或豁免。</p><p>v22 完整闭环、实际后退、最终停靠精度、实时和硬件仍未验收；没有训练或接入 VLM。默认仍 v17，累计仍 83 次导航／19213 次 SAM。</p></details></article></main>
<script>function showFrame(n){for(const id of [595,645]){document.getElementById('frame'+id).hidden=id!==n;document.getElementById('show'+id).setAttribute('aria-pressed',String(id===n));}}</script></html>'''
 replacements={'ILLUSTRATIONS':''.join(illustrations),'PAIR':str(pair),'FRONTPAIR':str(front['local_front']['sequences']),'YAW':f'{yaw:.2f}','TURN':str(probes['view_start']['command']),'ALIGN':str(front['command']),'VIDEO':video}
 # Single-pass substitution: never rescan embedded binary data for placeholders.
 doc=re.sub(r'@@([A-Z]+)@@',lambda m:replacements[m.group(1)],doc)
 (O/'index.html').write_text(doc)
 media[str((RUN/'index.html').relative_to(R))]=sha(RUN/'index.html')
 result=dict(passed=True,inputs_sha256=media,original_video_tag_sha256=hashlib.sha256(re.search(r'<video\b[\s\S]*?</video>',(RUN/'index.html').read_text()).group().encode()).hexdigest(),navigation_runs=0,model_calls=0,old_video_only=True,overlay='HTML SVG bounds from actual raw mask and workarea mask, original RGB bytes unchanged')
 (O/'report_media.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(report=str(O/'index.html'),bytes=len(doc.encode()),front_error_deg=yaw)))
if __name__=='__main__':main()
