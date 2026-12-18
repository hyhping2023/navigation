"""Compact video and factual RGB/SAM/depth/map diagnostic panels."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image,ImageDraw
from report import encode


def panel(folder):
    rows=[json.loads(s) for s in (folder/'decisions.jsonl').read_text().splitlines()]
    desired=[0,len(rows)-1]
    for stage in [2,3]:
        first=next((i for i,r in enumerate(rows) if r['stage']==stage),None)
        if first is not None:desired.append(first)
    receipts=[json.loads(p.read_text()) for p in (folder/'inference').glob('*.receipt.json')]
    selected=sorted(set(min(receipts,key=lambda r:abs(r['sequence']-i))['sequence'] if receipts else i for i in desired))
    metadata=[]
    for index in selected:
        color=np.asarray(Image.open(folder/'rgb'/f'{index:06d}.png').convert('RGB')).copy()
        receipt=next((r for r in receipts if r['sequence']==index),None)
        target_pixels=0
        if receipt is not None:
            request=next((p for p in (folder/'inference').glob('*.request.json') if json.loads(p.read_text())['sequence']==index),None)
            response=Path(str(request).replace('.request.json','.response.npz'))
            if response.exists():
                with np.load(response) as data:
                    masks=data['masks'];mask=np.any(masks,axis=0) if len(masks) else np.zeros(color.shape[:2],bool)
                target_pixels=int(mask.sum());color[mask]=(color[mask]*.55+np.array([255,196,80])*.45).astype(np.uint8)
        z=np.load(folder/'depth_f32'/f'{index:06d}.npy');valid=np.isfinite(z)
        scaled=np.clip(np.nan_to_num(z,nan=0)/2.88,0,1)
        depth=np.stack([scaled*255,(1-abs(scaled-.5)*2)*210,(1-scaled)*255],axis=-1).astype(np.uint8);depth[~valid]=0
        result=Image.new('RGB',(1024,700),(16,22,30));draw=ImageDraw.Draw(result)
        draw.text((16,10),f'{folder.name} | sequence={index} | t={rows[index]["observation_time_s"]:.1f}s | stage={rows[index]["stage"]} | {rows[index]["status"]}',fill='white')
        draw.text((16,36),'RGB + same-frame target SAM mask (yellow)',fill='white')
        result.paste(Image.fromarray(color).resize((640,360)),(16,60))
        draw.text((680,36),'Raw depth / invalid black',fill='white');result.paste(Image.fromarray(depth).resize((320,320)),(680,60))
        maps=sorted((folder/'maps').glob('*.npz'));available=[p for p in maps if int(p.stem)<=index]
        if available:
            with np.load(available[-1]) as data:
                for column,(free_key,occupied_key,title) in enumerate([
                    ('v4_local_free','v4_local_occupied','Recent measured ray map'),
                    ('v4_longterm_free','v4_longterm_occupied','Long-term measured ray map')]):
                    if free_key not in data:continue
                    free=data[free_key];occupied=data[occupied_key];rgb=np.full((*free.shape,3),(57,67,78),dtype=np.uint8)
                    rgb[free]=(49,152,120);rgb[occupied]=(235,118,101)
                    picture=Image.fromarray(rgb.transpose(1,0,2)[::-1]).resize((256,256),resample=Image.Resampling.NEAREST)
                    result.paste(picture,(16+column*285,440));draw.text((16+column*285,420),title,fill='white')
        draw.text((610,450),f'Target mask pixels: {target_pixels}',fill='white')
        draw.text((610,480),'Maps show only evidence at saved frame time.',fill='white')
        draw.text((610,510),'Green: ray-proven free; red: occupied.',fill='white')
        draw.text((610,540),'Depth and RGB have different original fields of view.',fill='white')
        path=folder/f'diagnostic_{index:06d}.png';result.save(path)
        metadata.append(dict(sequence=index,time_s=rows[index]['observation_time_s'],image=path.name,
            same_frame_semantic_overlay=receipt is not None,target_mask_pixels=target_pixels))
    (folder/'diagnostic_panels.json').write_text(json.dumps(metadata,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve()
    jobs=[out/'runs'/f'kitchen20_{i:02d}' for i in range(1,13)]+[out/'comparison_closed_loop'/b/'kitchen20_03' for b in ['newton_warp','ovrtx']]
    done=set()
    while len(done)<len(jobs):
        for folder in jobs:
            if folder in done or not(folder/'result.json').exists():continue
            encode(folder);panel(folder);done.add(folder);print(json.dumps(dict(folder=str(folder),media_complete=True)),flush=True)
        if len(done)<len(jobs):time.sleep(10)


if __name__=='__main__':main()
