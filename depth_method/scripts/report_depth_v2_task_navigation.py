"""Standalone task-grounded RGB and two-plane route review."""
import argparse
import base64
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]


def png(array):
    stream=io.BytesIO();Image.fromarray(array).save(stream,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(stream.getvalue()).decode()


def photo(source,sequence):
    path=source/'rgb'/f'{sequence:06d}.png'
    return 'data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()


def build(folder):
    cases=[]
    for name,title in [('door_cold_start_05','门口 05'),('workarea_random_cold_start_06','操作区 06')]:
        replay=folder/'real_task_replay'/name
        r=json.loads((replay/'report.json').read_text());source=ROOT/r['source']
        with np.load(replay/'planes.npz') as z:
            layers=[]
            for k in range(2):
                state=np.where(z['occupied'][:,:,k],2,np.where(z['free'][:,:,k],1,0)).astype(np.uint8)
                palette=np.array([[222,227,233],[106,211,171],[229,91,91]],np.uint8)
                layers.append(dict(image=png(palette[state].transpose(1,0,2)[::-1]),
                    cells=base64.b64encode(state.tobytes()).decode()))
            case=dict(title=title,name=name,origin=z['origin'].tolist(),resolution=float(z['resolution']),
                size=z['free'].shape[0],pose=z['current_pose'].tolist(),anchor=z['start_anchor'].tolist(),
                layers=layers,report=r,current_rgb=photo(source,r['final_source_sequence']),semantic_rgb=None,mask=None)
        seq=r['task']['semantic_source_sequence']
        if seq is not None:
            case['semantic_rgb']=photo(source,seq)
            with np.load(source/'inference'/f'{seq:06d}.response.npz') as data:
                if len(data['scores']):
                    index=int(np.argmin(abs(data['scores']-r['measured_target']['score'])))
                    mask=np.asarray(data['masks'][index],bool)
                    rgba=np.zeros((*mask.shape,4),np.uint8);rgba[mask]=[243,183,51,140]
                    case['mask']=png(rgba)
        cases.append(case)
    template=ROOT/'depth_method/assets/depth_v2_task_navigation_review.html'
    html=template.read_text().replace('__DATA__',json.dumps(cases,ensure_ascii=False,separators=(',',':')))
    target=folder/'Real_Task_Two_Plane_Navigation.html';target.write_text(html)
    return target


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    print(build(p.parse_args().output.resolve()))
