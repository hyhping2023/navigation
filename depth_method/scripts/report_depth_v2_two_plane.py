"""Offline two-plane route review; only recorded RGB-D replay artifacts."""
import argparse
import base64
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image


def build(folder):
    cases=[]
    for name,title in [('door_cold_start_05','门口 05'),('workarea_random_cold_start_06','操作区 06')]:
        source=folder/'causal_replay_cached'/name
        report=json.loads((source/'report.json').read_text())
        with np.load(source/'planes.npz') as z:
            layers=[]
            for k in range(2):
                state=np.where(z['occupied'][:,:,k],2,np.where(z['free'][:,:,k],1,0)).astype(np.uint8)
                # Image x = map x, image y runs from highest to lowest map y.
                palette=np.array([[222,227,233],[106,211,171],[229,91,91]],np.uint8)
                rgba=palette[state].transpose(1,0,2)[::-1]
                png=io.BytesIO();Image.fromarray(rgba).save(png,format='PNG')
                layers.append(dict(image='data:image/png;base64,'+base64.b64encode(png.getvalue()).decode(),
                    cells=base64.b64encode(state.tobytes()).decode()))
            best=next(i for i,q in enumerate(report['all_route_queries']) if q==report['selected_query'])
            cases.append(dict(title=title,name=name,origin=z['origin'].tolist(),resolution=float(z['resolution']),
                size=z['free'].shape[0],pose=z['current_pose'].tolist(),anchor=z['start_anchor'].tolist(),
                heights=z['heights'].tolist(),layers=layers,queries=report['all_route_queries'],best=best,
                mapping=report['mapping_including_alignment'],frames=report['source_frames']))
    template=Path(__file__).resolve().parents[1]/'assets/depth_v2_two_plane_review.html'
    html=template.read_text().replace('__DATA__',json.dumps(cases,ensure_ascii=False,separators=(',',':')))
    (folder/'Two_Plane_Navigation.html').write_text(html)
    return folder/'Two_Plane_Navigation.html'


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    print(build(p.parse_args().output))
