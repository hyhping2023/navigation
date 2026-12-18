"""Causal map display: distinguish candidate state from authorized motion."""
import math
import numpy as np
from PIL import ImageDraw
from build_three_stage_report import top_map as old_top_map, font

LABELS={'unobserved':'未观测','rejected_surface_geometry':'支承面几何拒绝',
        'rejected_map_boundary':'地图边界拒绝','rejected_obstacle':'已测障碍拒绝',
        'pending_depth_evidence':'待观测，落位未认证','certified_endpoint':'落位已认证，路线另检'}


def top_map(m,path,truth,anchor):
    image=old_top_map(m,path,truth,anchor);draw=ImageDraw.Draw(image)
    draw.rectangle((416,0,759,409),fill='#142333')
    state=str(m['goal_certification_state'].item())
    color='#75e6a3' if state=='certified_endpoint' else '#ff7b7b' if state.startswith('rejected') else '#ffe098'
    lines=['2D提议／3D车体认证','T：相机估计物体中心','P：几何停靠候选',LABELS.get(state,state),
           '黄色虚线：固定起点先验','青色：已走估计轨迹','紫色：二维路线提议','路线提议不授权运动',
           '绿：全高度自由投影','红：实测占据投影','灰蓝：部分高度被观测']
    for i,line in enumerate(lines):
        draw.text((426,8+35*i),line,font=font(18),fill=color if i==3 else '#c4d5e4')
    points=[np.array([[0.,0.]]),path[:,:2]]
    if m['target_center'].size:points.append(m['target_center'][None,:2])
    if m['goal'].size:points.append(m['goal'][None,:2])
    points=np.concatenate(points);low=points.min(0);high=points.max(0)
    center=(low+high)/2;extent=max(6.5,float((high-low).max())+1.5)
    def pixel(xy):return ((xy[0]-center[0])/extent*410+205,205-(xy[1]-center[1])/extent*410)
    route=m['stage2_guidance_path']
    if len(route)>1:draw.line([pixel(v)for v in route],fill='#c28bff',width=2)
    if m['goal'].size:
        goal=m['goal'];x,y=pixel(goal[:2])
        draw.ellipse((x-6,y-6,x+6,y+6),outline=color,width=3)
        draw.line([pixel(goal[:2]),pixel(goal[:2]+.45*np.array([math.cos(goal[2]),math.sin(goal[2])]))],fill=color,width=3)
    return image
