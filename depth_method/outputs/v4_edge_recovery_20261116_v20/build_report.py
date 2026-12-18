"""Self-contained implementation report using recorded data and actual receipts."""
import base64
import io
import json
import math
import re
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
    replay=read(OUT/'failure_replay.json');gate=read(OUT/'engineering_02/engineering_gate.json')
    integration=read(OUT/'integration_validation.json');arrival=replay['arrival_probe'];retreat=replay['retreat_probe']
    with np.load(CASE/'maps/001065.npz') as a:
        pose=a['pose'];origin=a['origin'];res=float(a['resolution']);free=a['single_free'];occ=a['single_occupied']
        x,y=pose[:2];lo=np.floor((pose[:2]-.75-origin)/res).astype(int);hi=np.ceil((pose[:2]+.75-origin)/res).astype(int)
        colors=np.full((*free.shape,3),.65);colors[free]=[.72,.90,.80];colors[occ]=[.85,.22,.24]
        fig,ax=plt.subplots(figsize=(7.5,6));ax.imshow(colors[lo[0]:hi[0],lo[1]:hi[1]].transpose(1,0,2),origin='lower',
            extent=[origin[0]+lo[0]*res,origin[0]+hi[0]*res,origin[1]+lo[1]*res,origin[1]+hi[1]*res])
        ax.add_patch(Circle((x,y),float(a['v3_circle_radius_m']),fill=False,color='#d98300',lw=2,label='Original rotation circle'))
        bounds=np.array([[-.2985,-.2375],[.277504,.237605]])+np.array([[-.04,-.04],[.04,.04]])
        corners=np.array([[bounds[0,0],bounds[0,1]],[bounds[1,0],bounds[0,1]],[bounds[1,0],bounds[1,1]],[bounds[0,0],bounds[1,1]]])
        c,s=np.cos(pose[2]),np.sin(pose[2]);corners=corners@np.array([[c,s],[-s,c]])+pose[:2]
        ax.add_patch(Polygon(corners,fill=False,color='#205caa',lw=2,label='Full-height body + original 4 cm margin'))
        route=np.asarray(retreat['path']);ax.plot(route[:,0],route[:,1],'--',color='#5d3597',lw=2,label='Unexecuted local motion candidate')
        ax.scatter([x],[y],color='black',s=20);ax.set_aspect('equal');ax.set_xlabel('Logged map X (m)');ax.set_ylabel('Logged map Y (m)')
        ax.set_title('106.5 s: archived map; no new navigation');ax.legend(loc='lower left',fontsize=8);fig.tight_layout()
        fig.savefig(OUT/'retreat_map.png',dpi=140);plt.close(fig)
    old=math.degrees(.06121109261928748);new=math.degrees(arrival['arrival']['yaw_error_rad'])
    measured=math.degrees(arrival['edge']['yaw_error_rad']);actual=15.483875
    body_command=retreat['candidate_returned_command_vw']
    direction='前移' if body_command[0]>0 else '后退'
    motion_text=(f'原卡点的离线探针选中 24 cm {direction}路径，返回 {abs(body_command[0])*100:.0f} cm/s 的请求，并通过原生整机／全部提前制动检查。没有执行动作，后续旧帧不作为这个请求的结果。' if any(body_command) else
        '已选出 24 cm 局部路径并通过原生整机／全部提前制动检查；旧记录没有该新动作所需的平移定位交接凭证，控制器仍输出零指令等待交接，没有绕过定位门。')
    html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>v20 前缘与恢复修复</title><style>body{font-family:system-ui,sans-serif;margin:0;background:#f3f6fa;color:#162333;line-height:1.7}main{max-width:1080px;margin:auto;padding:24px}article{background:white;border:1px solid #dae2ec;border-radius:12px;padding:24px;margin:20px 0}h1{font-size:30px}h2{font-size:22px}p{margin:12px 0}.tag{color:#065b46;font-weight:650}.warn{background:#fff4d7;padding:14px;border-radius:8px}img{max-width:100%;height:auto;border-radius:6px}table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:10px;border-bottom:1px solid #d8e1ec}a{color:#175db0;overflow-wrap:anywhere}code{overflow-wrap:anywhere}details{padding:12px;background:#f4f7fb}.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}@media(max-width:650px){main{padding:12px}article{padding:16px}.grid{grid-template-columns:1fr}h1{font-size:25px}th,td{padding:6px;font-size:14px}}</style><main>
<p class="tag">独立候选 · v20 · 原结果保留</p><h1>修正错误的前缘参考与无效恢复循环</h1>
<p>从 v19 失败记录出发，改进前缘拟合与近处停稳确认，并增加受限的整机几何前移／后退分支。默认最终版仍为 v17。</p>
<article><h2>验证范围</h2><p><b>ENGINEERING</b> 完整工程检查通过，包含原 2353 项及新增 38 项；未过滤、跳过或豁免。</p>
<p>496 份候选来源；COMPAT 项 Sim 6.2 准入／准备检查通过。新增导航 0、模型调用 0，累计仍为 82 次导航／19076 次 SAM。</p>
<p class="warn">本报告验证实现与已有记录上的独立组件。尚未验证 v20 完整闭环、后退的实际执行及最终停靠精度；不能把旧图像接在新指令后面当作新轨迹。</p></article>
<article><h2>案板：新鲜的方向测量才能用于到位</h2><div class="grid"><img src="BOARDIMAGE" alt="原 v19 在 79.2 秒误判到达的 RGB 图像"><div>
<table><thead><tr><th>79.2 秒同一状态</th><th>前缘偏角</th></tr></thead><tbody><tr><td>原控制器旧参考</td><td>OLD°</td></tr><tr><td>v20 停稳测量</td><td>NEW°</td></tr><tr><td>独立实体复核</td><td>15.48°</td></tr></tbody></table>
<p>原控制器使用 57.4 秒锁定的前缘，在 79.2 秒误判进入 5° 到达窗口。原拟合还会将水平桌面内部的斜线选成前缘。</p></div></div>
<p>v20 复用已有深度表面法线和不连续点过滤，排除水平面后拟合前缘。临近到位时，以同一停稳窗口的两份独立深度确认方向；旧地图前缘不能代替这项确认。确认后短时保持，避免每帧追逐测量抖动；沿用原 2 秒时效，未刷新旧来源时间。</p>
<p>原 79.2 秒状态回放中，新控制器拒绝到达，并生成朝正确方向的小角度转向请求，该请求通过原整机、外接圆及全部提前制动检查；请求没有执行。</p></article>
<article><h2>恢复：允许检查实际车身的退让路径</h2><div class="grid"><img src="MAPIMAGE" alt="106.5 秒原地图、外接圆、整机包围与未执行后退候选"><div>
<p>原 43.78 cm 外接圆被一个占据格侵入约 8.8 mm。三轮重观测的 90 帧最终指令全部为零，却仍用尽恢复次数。</p>
<p>当前外接圆受阻时，先停车，再检查原距离上限内的短直线前移或后退：目标位置必须恢复外接圆净空，沿途整机包围、原 4 cm 余量、未知／过期／待校正证据、定位交接及全部提前制动检查仍然适用。普通通行继续使用原外接圆。</p>
<p>RETREATRESULT</p></div></div>
<p>被拒绝的重观测请求不再消耗恢复次数；短途动作首次发出认证非零指令才记一次。转向超时与转向完成分别记录，等待仍受原无进展时间限制。</p></article>
<article><h2>可复核文件</h2><p><a href="failure_replay.json">原失败记录回放与因果输入</a> · <a href="engineering_02/engineering_gate.json">完整工程检查</a> · <a href="integration_validation.json">兼容检查</a> · <a href="browser_validation.json">离线页面检查</a> · <a href="delivery_receipt.json">交付凭证</a></p>
<details><summary>来源、入口与限制</summary><p>候选：depth_method/candidates/rgbd-v4-target-centered-v20。显式入口 run.py --mode verify/prepare 与 run_sim62.py；共享默认批处理仍为 v17。原场景、材质、任务初态、WFOV 参数、量程、地图生成规则、到达评分和运行预算保持。独立记录上的几何检查不等于新动作执行；下一次闭环需用本候选及匹配完整工程回执，并核对新输出绑定的登记。</p><p>先前 v19 整例仍为 0/1；本页不重计旧成绩，也未将 v20 提升为默认。首次离线回放因审计脚本对列表使用 abs 而中断，修正为 NumPy 数组运算后重建原因果地图；策略及测试未改。首版只检查直线后退，原卡点后方外接圆仍被挡；首版失败和 2389 项工程回执保留，最终方案在相同距离／速度上限内检查前移与后退两种直线路径。<a href="audit_tooling_attempts.json">工具修正与原失败记录</a>保留。</p></details></article></main></html>'''
    substitutions=dict(ENGINEERING=f"{gate['passed']} / {gate['total']}",COMPAT=str(integration['checks_count']),
        BOARDIMAGE=image(CASE/'rgb/000792.png'),MAPIMAGE=image(OUT/'retreat_map.png'),OLD=f'{old:.2f}',NEW=f'{new:.2f}',RETREATRESULT=motion_text)
    html=re.sub('|'.join(substitutions),lambda match:substitutions[match.group()],html)
    (OUT/'index.html').write_text(html)
    print(json.dumps(dict(report=str(OUT/'index.html'),arrival_error_deg=new,retreat_issue=body_command)))

if __name__=='__main__':main()
