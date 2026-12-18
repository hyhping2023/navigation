"""Build an independent post-execution diagnosis; preserve the original report."""
from pathlib import Path
import base64, hashlib, html, json, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, Polygon, Rectangle, Wedge

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'depth_method/outputs/femto_docking_goal_audit_20261030_v1'
NATIVE = ROOT/'depth_method/outputs/femto_full36_native_20261029_v1'


def main():
    goals = json.loads((OUT/'audit_receipt.json').read_text())
    stop = json.loads((OUT/'workarea06_stop_analysis.json').read_text())
    visibility = json.loads((OUT/'workarea06_visibility_analysis.json').read_text())
    fp = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    plt.rcParams.update({'font.family': fp.get_name(), 'axes.unicode_minus':False, 'font.size':10})
    fig, (ax, bx) = plt.subplots(1,2,figsize=(13.2,6.2),layout='constrained')
    data = np.load(NATIVE/'door_cold_start_05/maps/000185.npz')
    config = json.loads((NATIVE/'door_cold_start_05/derived_config.json').read_text())
    ijk = data['occupied_ijk']; xy = data['origin']+(ijk[:,:2]+.5)*float(data['resolution'])
    xyz = np.column_stack((xy,data['z'][ijk[:,2]])); goal = data['goal']; angle=goal[2]
    rot = np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
    local = xyz.copy();local[:,:2]=(xy-goal[:2])@rot
    inside = np.zeros(len(xyz),bool)
    for box in config['robot']['collision_boxes_base']:
        center=np.array(box['center']); half=np.array(box['size'])/2
        inside |= (np.abs(local-center)<=half).all(1)
        vertices=(center[:2]+np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*half[:2])@rot.T+goal[:2]
        ax.add_patch(Polygon(vertices,facecolor='#2563eb22',edgecolor='#2563eb',lw=1.8,zorder=3))
    assert int(inside.sum()) == 134
    cells=np.unique(xy,axis=0)
    ax.scatter(cells[:,0],cells[:,1],s=18,marker='s',c='#dfb0ab',alpha=.65,label='已测占据：各高度投影')
    ax.scatter(xy[inside,0],xy[inside,1],s=25,marker='s',c='#b91c1c',label='车体内部的占据体素')
    ax.scatter(*goal[:2],s=100,c='#f59e0b',edgecolor='black',zorder=5,label='P：未认证几何候选')
    ax.scatter(*data['target_center'][:2],s=90,c='#c026d3',marker='D',zorder=5,label='T：物体估计中心')
    ax.scatter(*data['target_surface'][:2],s=45,c='#222222',marker='x',zorder=5,label='拟合面锚点')
    ax.plot([data['target_surface'][0],goal[0]],[data['target_surface'][1],goal[1]],'--',c='#a16207')
    ax.annotate('134 个占据体素中心\n落在未加安全边距的车体内',xy=goal[:2]+[.16,.10],xytext=goal[:2]+[-.25,.45],
                arrowprops={'arrowstyle':'->','color':'#b91c1c'},color='#991b1b',fontsize=10)
    ax.set(xlim=(goal[0]-.55,data['target_center'][0]+.25),ylim=(goal[1]-.64,goal[1]+.69),
           xlabel='RGB-D 地图 X / m',ylabel='RGB-D 地图 Y / m',title='门口 05：候选 P 有真实的车体碰撞\n18.5 s 同时刻地图；蓝色为车体代理')
    ax.set_aspect('equal');ax.grid(alpha=.16);ax.legend(loc='lower left',fontsize=8)

    focus=next(x for x in stop['focus'] if x['sequence']==317); pose=np.array(focus['current_pose'])
    a=pose[2];r=np.array([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]])
    prior=(-pose[:2])@r
    bx.add_patch(Circle((-prior[1],prior[0]),.5,facecolor='#dbeafe',edgecolor='#3b82f6',ls='--',lw=1.7,label='固定起点 0.50 m 先验'))
    bx.add_patch(Wedge((0,.13),.65,30,150,facecolor='#fef3c7',alpha=.6,label='名义水平视场示意'))
    bx.add_patch(Rectangle((-.2375,-.155),.475,.25,facecolor='#2563eb33',edgecolor='#2563eb',lw=2,label='此高度的上身代理'))
    bx.add_patch(Rectangle((-.2775,-.195),.555,.33,fill=False,edgecolor='#2563eb',ls=':',lw=1.7,label='上身 4 cm 安全边距'))
    points=np.array(focus['candidates'][-1]['missing_shell']['examples_map_xyz_m'])
    body=(points[:,:2]-pose[:2])@r; unique=np.unique(np.round(body,7),axis=0)
    bx.scatter(-unique[:,1],unique[:,0],s=65,marker='s',c='#c026d3',zorder=6,label='无自由证明的小体素')
    bx.scatter(0,.13,s=70,c='#111827',marker='^',zorder=6,label='固定前视深度相机')
    bx.annotate('右前安全边界的盲区\n高度 0.89–1.09 m',xy=(-body[0,1],body[0,0]),xytext=(.36,.34),
                arrowprops={'arrowstyle':'->','color':'#a21caf'},color='#a21caf',ha='center')
    bx.annotate('先验仍锚定起点',xy=(-prior[1],prior[0]),xytext=(-.44,-.56),arrowprops={'arrowstyle':'->','color':'#2563eb'},color='#1d4ed8')
    bx.set(xlim=(-.62,.68),ylim=(-.83,.65),xlabel='车体右侧方向 / m',ylabel='车体前进方向 / m',
           title='操作区 06：前进约 30 cm 后，右前边界缺证据\n31.7 s；上身高度切片，不是地面障碍')
    bx.set_aspect('equal');bx.grid(alpha=.16);bx.legend(loc='lower right',fontsize=8)
    image_path=OUT/'docking_failure_evidence.png';fig.savefig(image_path,dpi=160);plt.close(fig)

    rows=''.join('<tr><td>'+html.escape(x['case'])+'</td><td>'+str(x['source_snapshot_occupied_centers_inside_body'])+'</td><td>'+
        ('已测障碍与车体重叠' if x['endpoint_collision_with_measured_occupied_voxels'] else '仅凭此项不能确认可停靠')+'</td></tr>' for x in goals['cases'])
    embedded=base64.b64encode(image_path.read_bytes()).decode()
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Femto 停靠候选与停车原因诊断</title><style>
body{max-width:1150px;margin:32px auto;padding:0 20px;color:#182233;background:#f8fafc;font:16px/1.7 system-ui,sans-serif;overflow-wrap:anywhere}
h1{font-size:29px}h2{font-size:22px;margin-top:30px}.lead{background:#fff4d7;border-left:5px solid #f59e0b;padding:16px}
img{width:100%;background:white;border-radius:12px}table{width:100%;table-layout:fixed;border-collapse:collapse;background:white;font-size:14px}td,th{padding:9px;border:1px solid #cbd5e1;text-align:left;overflow-wrap:anywhere}
code{word-break:break-word}.note{color:#526174;font-size:14px}.chips{display:flex;gap:12px;flex-wrap:wrap}.chips span{background:white;border:1px solid #cbd5e1;border-radius:10px;padding:9px 14px}
</style><h1>为什么这些 case 会停车？</h1><p class="note">2026-10-30 · 原 36 例的事后诊断 · 无新增仿真、无控制器修改、无重新计分</p>
<p class="lead"><b>发现两个独立缺陷：</b>部分几何停靠候选没有经过完整车体落位检查；操作区 06 则在相机近侧上部盲区缺证据后，缺少主动补看和换路恢复，持续停车。</p>
<img alt="左侧为门口05候选车体与已测障碍重叠；右侧为操作区06固定起点先验之外的右前上部证据缺口" src="data:image/png;base64,'''+embedded+'''">
<h2>1. P 点确实存在生成缺陷</h2>
<p>在线代码先从通用 table 掩码内拟合竖直面，以目标与面锚点相距不超过 0.6 m 作关联，再把目标中心投到无限延伸的拟合平面上，沿朝向机器人一侧的法线外移“车体前沿 27.75 cm＋停距 12 cm”。代码没有先验证有限操作边界、目标落位时完整车体、以及到该位置的可达路线。</p>
<p>门口 05 的拟合面锚点高度约 34 cm，而案板中心约 87 cm；该面没有被证明是实际操作外沿，不能据此断言它具体属于桌腿、横梁还是另一张桌子。其候选 P 在生成时刻就已经与已观测障碍重叠。</p>
<table><thead><tr><th>案例</th><th>同一来源时刻：车体内占据体素中心数</th><th>占据审计结论</th></tr></thead><tbody>'''+rows+'''</tbody></table>
<p>6 个有几何目标估计的案例中，3 个候选放上完整车体后与已测占据体素重叠。其余 3 个没有发现此类占据重叠，但这项审计没有重建全部自由证据，不能宣布它们已通过停靠认证。P 的中心点没有落入原始 5 cm 占据格，也不能代表整台机器人放得下。</p>
<p><b>原 HTML 将 P 称为“停车点”不够准确，应标为“未认证几何候选”。</b>下游短动作的安全检查会拦截动作，但它不会自动纠正错误目标。10 cm 显示聚合可能使中心格显红；完整车体与障碍重叠的问题已由原始 5 cm／3D 数据独立确认。</p>
<h2>2. workarea_random_cold_start_06 的直接停车原因</h2>
<div class="chips"><span>19.1 s 完成环视</span><span>实际移动约 30.3 cm</span><span>31.7–39.7 s 连续停车</span></div>
<p>日志的拒绝原因为 <code>unobserved_new_3d_body_volume</code>。对 29.0、31.7、39.7 秒的毫米深度因果重放，前进候选都存在同一侧的上部证据缺口；这些首次拒绝查询中没有测得占据体素。</p>
<table><tr><th>31.7 s 候选速度</th><th>0.4 s 内首次拒绝位移</th><th>缺口</th></tr>
<tr><td>0.12 m/s</td><td>1.6 cm</td><td>右前上部 24 个精细体素</td></tr>
<tr><td>0.06 m/s</td><td>1.2 cm</td><td>右前上部 16 个精细体素</td></tr>
<tr><td>0.015 m/s</td><td>6 mm</td><td>右前上部 16 个精细体素</td></tr></table>
<p>缺口位于离地 <b>0.8875–1.0875 m</b>、当前车体右侧约 26–27 cm 处。它属于上身安全边界附近的新扫掠空间，不是地面低矮障碍。固定前视相机无法在当前姿态测到该区域；16 个精细体素都处于当前名义视场之外或最小测距之内。它们也未由冻结控制器保留的合格历史深度帧证明。</p>
<p>机器人离开起点约 30 cm 后，部分车体边界越过原固定 0.50 m 先验；该先验不随车移动。地面看起来宽敞不能证明上身安全边界有自由空间。单纯继续降速或在同一方向停车采图不会补齐这块盲区。</p>
<h2>3. 为什么没有自己补看？</h2>
<p>近距控制器的 <code>CloseApproachPolicy._travel</code> 在保有目标时直接调用局部 <code>_goto</code>，尝试朝目标的直行、小弧线和慢速动作。全部认证失败后直接返回零指令，没有转入父类的主动重新观察流程，也没有重新选择绕行路线。本轮默认 <code>peek_side=0</code>，预设补看分支未启用。</p>
<p>06 例停车时朝估计 P 的路径方向已基本摆正：39.7 秒路径方位误差约 <b>0.03°</b>，于是候选角速度为零，没有主动转头补看。报告的 <b>70.92°</b> 是相对最终靠桌姿态的偏角，不能当作当前路径转向误差。45.7 cm 是沿参考操作前沿法线的有符号投影，横向仍差 125.7 cm；实际还没有接近目标。</p>
<h2>4. 后续修复顺序</h2>
<ol><li>先关联正确的操作外沿，检查有限边界；对每个候选执行完整车体落位与路线检查，区分“几何候选／未知待观测／已认证／障碍拒绝”。</li>
<li>把接近失败接回恢复流程：依据缺口位置，在当前已经认证的空间内选择转向补看或其他前进路径，并在进入近侧盲区之前预先积累深度证据。恢复动作同样经过完整扫掠与提前制动检查。</li>
<li>只在接近路线与停靠候选均成立后进行末端摆正；先复测上述错误候选和 06 例，再扩展其余任务。不能把扩大先验、未知格放行或缩车体作为修复。</li></ol>
<p class="note">证据边界：本次重放使用归档毫米深度、记录的 RGB-D 位姿与冻结源码，未获得原在线浮点深度；精细缺口位置属于该因果重放。06 例 220 条实际非零指令在本次重放均通过；这不改变原 36 例另一个案例 100 条安全重放拒绝的记录。其余 29 个探索路线失败和 2 个启动超时未在本报告逐一完成根因复现。旧 36 例严格 0/36、实用 0/36、零碰撞的结果保持。</p>
</html>'''
    report=OUT/'Femto_Docking_Diagnosis.html';report.write_text(page)
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [image_path,report,OUT/'audit_receipt.json',OUT/'workarea06_stop_analysis.json',OUT/'workarea06_visibility_analysis.json']}
    (OUT/'diagnosis_manifest.json').write_text(json.dumps(dict(scope='post_execution_diagnosis_only',
        original_native_results_modified=False,active_navigation_controller_modified=False,
        source_archive_count=visibility['eligible_source_count'],artifacts_sha256=hashes),ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'report':str(report),'figure':str(image_path),'eligible_history_frames':visibility['eligible_source_count']}))


if __name__=='__main__':
    main()
