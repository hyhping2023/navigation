import json,sys,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
O=Path(__file__).resolve().parent;R=O.parents[2];C=R/'depth_method/candidates/rgbd-v4-target-centered-v35';CASE=R/'classroom_scene/evaluations/kitchen20_sim62_sink03_v33_local_20261118_r1/runs/kitchen20_03'
sys.path[:0]=[str(C/'source/depth_method'),str(C/'source/our_method')]
from rgbd_v4.basin_sim_policy import BasinSimPolicy
from rgbdnav.contracts import transform
cfg=json.loads((CASE/'derived_config.json').read_text().replace('dev-v33','dev-v35'));p=BasinSimPolicy(cfg,'sink')
try:
 d=json.loads((O.with_name('v4_basin_parked_20261118_v33')/'front_center_diagnosis.json').read_text());points=np.asarray([d['source_raw_ray_point'],d['measured_front_plane_center']]);optical=transform(points,p.target.rgb_from_base);uv=(optical@p.adapter.kr.T)[:,:2]/optical[:,2,None]-.5
 image=Image.open(CASE/'rgb/000460.png').convert('RGB');draw=ImageDraw.Draw(image);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',22)
 draw.rectangle((0,0,1280,100),fill='#0c1522');draw.text((18,12),'Actual v33 source46.0s | offline geometry diagnosis only',font=font,fill='white');draw.text((18,48),'Red: old image-ray/median-range point; cyan: measured front-wall centre',font=font,fill='white')
 for (u,v),color in zip(uv,['#ff7979','#32fff0']):
  draw.ellipse((u-13,v-13,u+13,v+13),outline=color,width=4);draw.line((u-23,v,u+23,v),fill=color,width=3);draw.line((u,v-23,u,v+23),fill=color,width=3)
 draw.line((*uv[0],*uv[1]),fill='yellow',width=3);draw.text((18,660),f'Measured XY difference: {d["difference_xy_m"]*100:.2f}cm; same frame/depth/mask; no new motion',font=font,fill='yellow')
 image.save(O/'same_frame_center_diagnosis.jpg',quality=92)
 (O/'center_figure_provenance.json').write_text(json.dumps(dict(source_case=str(CASE.relative_to(R)),source_sequence=460,points_base=points.tolist(),pixels=uv.tolist(),new_model_calls=0,new_navigation_runs=0),indent=2)+'\n')
 print('same_frame_center_diagnosis.jpg')
finally:p.shutdown()
