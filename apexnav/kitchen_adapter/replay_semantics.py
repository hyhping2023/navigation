"""Offline keyframe perception replay for reports; never alters recorded rollouts."""

from __future__ import annotations
import argparse
from pathlib import Path
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .evaluation import read_json, write_json, sha256


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation',type=Path,required=True)
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args()
    import torch,cv2
    torch.set_num_threads(8);cv2.setNumThreads(4)
    from .perception import Perception
    root=args.evaluation.resolve();manifest=read_json(root/'manifest.json')
    config=manifest['adapter_config'];output=root/'semantic_replay';output.mkdir(exist_ok=True)
    source=Path(__file__).with_name('perception.py')
    if sha256(source)!=manifest['evaluation_source_sha256']['kitchen_adapter/perception.py']:
        raise RuntimeError('Perception source differs from the evaluated version')
    status={'phase':'loading_models','completed_keyframes':0,'expected_keyframes':len(manifest['cases'])*3}
    write_json(output/'status.json',status)
    model=Perception(config,args.device);started=time.time();records=[]
    try:font=ImageFont.truetype('DejaVuSans.ttf',13)
    except OSError:font=ImageFont.load_default()
    for case in manifest['cases']:
        folder=root/'episodes'/case['id'];result=read_json(folder/'result.json')
        destination=output/case['id'];destination.mkdir(exist_ok=True)
        for tag,index in [('first',0),('middle',result['frames']//2),('last',result['frames']-1)]:
            record_path=destination/(tag+'.json')
            if record_path.exists():
                record=read_json(record_path)
            else:
                frame=folder/'rgb'/f'frame_{index:06d}.png'
                rgb=np.asarray(Image.open(frame).convert('RGB')).copy()
                tick=time.time();detections,itc=model.step(rgb,case['task']['target']['name'])
                heat=np.zeros(rgb.shape[:2],np.float32);items=[]
                for detection in detections:
                    yy,xx=np.where(detection.mask)
                    if not len(xx):continue
                    if detection.label_index==0:
                        heat=np.maximum(heat,detection.mask.astype(np.float32)*detection.score)
                    items.append({'name':detection.name,'label_index':detection.label_index,'score':detection.score,
                        'mask_pixels':int(detection.mask.sum()),'bbox_xyxy':[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())]})
                mapped=cv2.cvtColor(cv2.applyColorMap(np.rint(heat*255).astype(np.uint8),cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB)
                overlay=rgb.astype(float);active=heat>0
                overlay[active]=.42*overlay[active]+.58*mapped[active]
                image=Image.fromarray(np.clip(overlay,0,255).astype(np.uint8));draw=ImageDraw.Draw(image)
                for item in items:
                    color='#ff6c43' if item['label_index']==0 else '#39a5ff'
                    draw.rectangle(item['bbox_xyxy'],outline=color,width=2)
                    x,y=item['bbox_xyxy'][:2]
                    draw.text((x,max(24,y-16)),f"{item['name']} {item['score']:.2f}",font=font,fill=color,stroke_width=1,stroke_fill='black')
                draw.rectangle((0,0,rgb.shape[1],23),fill='#101b2b')
                draw.text((6,3),f"OFFLINE REPLAY | {case['task']['target']['name']} | t={index/10:.1f}s | ITC={itc:.3f}",font=font,fill='white')
                image.save(destination/(tag+'.jpg'),quality=90)
                np.savez_compressed(destination/(tag+'.npz'),target_score_mask=heat.astype(np.float16),
                    masks=np.stack([d.mask for d in detections]) if detections else np.empty((0,*rgb.shape[:2]),dtype=bool),
                    scores=np.asarray([d.score for d in detections],dtype=np.float32),
                    label_indices=np.asarray([d.label_index for d in detections],dtype=np.int32))
                record={'episode':case['id'],'keyframe':tag,'frame_index':index,'time_s':index/10,
                    'category':case['task']['target']['name'],'source_rgb':str(frame.relative_to(root)),
                    'source_rgb_sha256':sha256(frame),'source':'offline_replay_fixed_evaluated_perception_weights',
                    'original_closed_loop_output':False,'itm_cosine':itc,'detections':items,
                    'target_mask_pixels':int(active.sum()),'maximum_target_detection_score':float(heat.max()),
                    'heatmap_definition':'Target detection score filled inside its binary MobileSAM mask; maximum over target detections. Not per-pixel probability or attention.',
                    'overlay':str((destination/(tag+'.jpg')).relative_to(root)),'latency_wall_s':time.time()-tick}
                write_json(record_path,record)
            records.append(record)
            status.update(phase='running',completed_keyframes=len(records),episode=case['id'],keyframe=tag,wall_seconds=time.time()-started)
            write_json(output/'status.json',status)
            print(f"{len(records)}/{status['expected_keyframes']} {case['id']} {tag}",flush=True)
    write_json(output/'manifest.json',{'source':'offline perception replay, separate from original inference records',
        'perception_source_sha256':sha256(source),'weights':manifest['weight_receipts'],'records':records})
    status.update(phase='completed',wall_seconds=time.time()-started)
    write_json(output/'status.json',status)


if __name__=='__main__':main()
