"""Fast independent semantic entry replay before the causal geometry replay."""
import json
import time
from pathlib import Path
import numpy as np
from PIL import Image
from replay_local import OUT,CASE,read,write,LoggedGraph,poll_entry,NativeFrame,WorkareaViewTrack
from femto_dev.navigation import NativeAdapter

def main():
    config=read(CASE/'derived_config.json');g=LoggedGraph();adapter=NativeAdapter(config)
    tracks={n:WorkareaViewTrack(config,'sink',adapter,g) for n in ('basin','faucet')}
    rows=list(map(json.loads,(CASE/'decisions.jsonl').open()))
    records={n:[] for n in tracks};window=None;began=time.monotonic()
    for seq,row in enumerate(rows):
        stopped=bool(np.max(abs(np.asarray(row['receiver_applied_vw'])))<=.005)
        window=(row['observation_time_s'] if window is None else window) if stopped else None
        if row['goal_category']!='sink':continue
        g.update(row);stamp=row['observation_time_s']
        for name,track in tracks.items():
            response=(OUT/'inference'/f'{seq:06d}.npz') if name=='basin' else CASE/'inference'/f'{seq:06d}.response.npz'
            if not response.exists():continue
            frame=NativeFrame(np.asarray(Image.open(CASE/'rgb'/f'{seq:06d}.png').convert('RGB')),
                np.load(CASE/'depth_f32'/f'{seq:06d}.npy'),stamp,stamp,stamp,seq)
            with np.load(response) as z:ds=[dict(mask=m.copy(),score=float(s)) for m,s in zip(z['masks'],z['scores'])]
            since=max(window,97.8) if window is not None and stamp>=97.8 else window
            r=poll_entry(track,g,row,frame,ds,since);r['original_stopped']=stopped;r['window_s']=since
            records[name].append(r)
    summary={n:dict(requests=len(rs),detections=sum(r['detections']>0 for r in rs),
        metric_observations=sum(r['association'].get('reason') in (
            'same_instance_stopped_view_consensus_pending','stopped_complete_pair_committed',
            'stopped_window_geometry_already_committed','complete_view_waiting_for_stop') for r in rs),
        commits=[dict(sequence=r['sequence'],center=r['center'],association=r['association']) for r in rs if r['committed']])
        for n,rs in records.items()}
    write(OUT/'perception_replay.json',dict(completed=True,summary=summary,observations=records,
        elapsed_s=time.monotonic()-began,new_model_calls=0,new_navigation_runs=0,
        scope='Original stopped windows and same-frame RGB-D through the ordinary polling entry only'))
    print(json.dumps(summary,default=lambda v:v.tolist() if hasattr(v,'tolist') else v),flush=True)

if __name__=='__main__':main()
