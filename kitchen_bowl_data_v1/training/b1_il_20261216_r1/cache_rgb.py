"""Build an ordered B1 RGB cache on CPU. Import decode() for the same online transform."""
from __future__ import annotations
from pathlib import Path
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
import numpy as np
import cv2


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
STEM = HERE.parent / 'data' / 'b1_normal_recovery'
HEIGHT, WIDTH = 48, 64


def decode(jpeg_bytes: bytes) -> np.ndarray:
    """Decode a single JPEG into contiguous HWC uint8 RGB at 48 by 64."""
    frame = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_REDUCED_COLOR_4)
    if frame is None or frame.size == 0:
        raise ValueError("JPEG decode failed")
    frame = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def check(valid, message):
    if not valid:
        raise ValueError(message)


def episode(i):
    rel = meta["source_paths"][i]
    base = REPO / rel
    start, end = int(off[i]), int(off[i+1])
    n = end-start
    seed = meta['source_seeds'][i]
    ctx = f"episode {i} ({rel})"
    manifest = json.loads((base / 'manifest.json').read_bytes())
    result = json.loads((base / 'result.json').read_bytes())
    m = manifest
    check(m['seed']==seed and m['task']=='B1' and m['control_hz']==5, ctx+' metadata')
    check(m['episode_id']==result['episode_id'] and result['decisions']==n and result['final']['success'],ctx+' result')
    check(np.all(seeds[start:end]==seed) and np.all(epi[start:end]==i),ctx+' NPZ boundary')
    raw = (base / 'actions.jsonl').read_bytes()
    check(sha(raw)==result['evidence_sha256']['actions.jsonl'],ctx+' actions digest')
    lines = raw.splitlines()
    check(len(lines)==n,ctx+' length')
    old_sha = None
    prev = None
    out = np.empty((n,HEIGHT,WIDTH,3),dtype=np.uint8)
    xf = np.empty((n,24),dtype=np.float32)
    ya = np.empty((n,22),dtype=np.float32)
    dt_err = 0.
    repeat=0
    blanks=0
    jpeg_hashes = []
    for j, line in enumerate(lines):
        rec=json.loads(line)
        ob=rec['observation']
        act=rec['action']
        loc=f"{ctx}:row {j}"
        check(rec['step']==ob['step']==j and bool(ob['reset'])==(j==0),loc+' step')
        check(ob['episode_seed']==seed and ob['episode_id']==m['model_episode_id'],loc+' episode')
        check(ob['joint_names']==m['joint_names'] and ob['joint_limits']==m['joint_limits'],loc+' joint layout')
        check(ob['previous_action']==prev,loc+' previous action')
        check(ob['dt']==.2,loc+' dt')
        dt_err=max(dt_err,abs(ob['t']-j/5))
        check(act['done']==(j==n-1),loc+' done')
        check(rec['image']==f'rgb-{j:05d}.jpg' and ob['rgb_encoding']=='jpeg',loc+' frame id')
        buf=(base / rec['image']).read_bytes()
        digest=sha(buf)
        check(digest==rec['sha256'],loc+' JPEG digest')
        repeat+=int(digest==old_sha)
        old_sha=digest
        jpeg_hashes.append(bytes.fromhex(digest))
        out[j]=decode(buf)
        blanks+=int(out[j].max()==out[j].min())
        xf[j]=frame_features(ob)
        ya[j]=action_target(ob,act)
        prev=act
    check(dt_err<1e-7,ctx+f' time {dt_err}')
    f_err=float(np.max(np.abs(xf-features[start:end])))
    a_err=float(np.max(np.abs(ya-actions[start:end])))
    check(f_err<1e-6 and a_err<1e-6,ctx+f" mismatch features={f_err} actions={a_err}")
    images[start:end]=out
    return dict(i=i,n=n,dt_err=dt_err,f_err=f_err,a_err=a_err,repeat=repeat,blanks=blanks,hashes=jpeg_hashes)


def publish(report):
    temp=HERE/'.rgb_audit.tmp'
    temp.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    temp.replace(HERE/'rgb_audit.json')


def main():
    global meta,off,features,actions,epi,seeds,images,frame_features,action_target
    sys.path.insert(0,str(REPO))
    from training.b1_common import frame_features,action_target
    cv2.setNumThreads(1)
    t0=time.monotonic()
    meta=json.loads(STEM.with_suffix('.json').read_bytes())
    with np.load(STEM.with_suffix('.npz'),allow_pickle=False) as d:
        features,actions,off,epi,seeds,lens=(d[k] for k in ['features','actions','episode_offset','episode_index','seeds','episode_lengths'])
    N=meta['steps']; E=meta['successful']
    check((N,E)==(122559,539),'unexpected size')
    check(features.shape==(N,24) and actions.shape==(N,22) and epi.shape==seeds.shape==(N,), 'NPZ shape')
    check(off[0]==0 and off[-1]==N and len(off)==E+1 and np.array_equal(np.diff(off),lens),'NPZ offsets')
    check(E==len(meta['source_paths'])==len(set(meta['source_paths']))==len(meta['source_seeds']),'source IDs')
    tmp=HERE/'.images.partial.npy'
    shape=(N,HEIGHT,WIDTH,3)
    images=np.lib.format.open_memmap(tmp,mode='w+',shape=shape,dtype=np.uint8)
    audit=dict(status='running',shape=shape,dtype='uint8',layout='NHWC RGB',npz_sha256=sha(STEM.with_suffix('.npz').read_bytes()),
            manifest_sha256=sha(STEM.with_suffix('.json').read_bytes()),script_sha256=sha(Path(__file__).read_bytes()),
            opencv=cv2.__version__,transform='IMREAD_REDUCED_COLOR_4 -> INTER_AREA -> BGR2RGB',
            checks='episode, seed, reset, step, dt, action chain, terminal, NPZ offsets, feature/action recomputation, manifest joint order, action log SHA-256, JPEG filenames and SHA-256',
            note='JPEG is paired with the current pre-action observation in the log. No independent camera hardware timestamp available. Clock errors refer to logged observation time only.')
    stats=[]; allsha=set()
    print('starting',shape,flush=True)
    try:
        with mp.get_context('fork').Pool(4) as pool:
            for r in pool.imap_unordered(episode,range(E),chunksize=1):
                allsha.update(r.pop('hashes'))
                stats.append(r)
                if len(stats)%25==0 or len(stats) in (1,E):
                    audit.update(verified_episodes=len(stats),verified_frames=sum(s['n'] for s in stats),seconds=round(time.monotonic()-t0,2))
                    publish(audit)
                    print(len(stats),audit['verified_frames'],audit['seconds'],flush=True)
        check({s['i'] for s in stats}==set(range(E)) and audit['verified_frames']==N,'coverage')
        images.flush()
        audit.update(unique_jpegs=len(allsha),adjacent_identical_jpegs=sum(s['repeat'] for s in stats),constant_thumbnails=sum(s['blanks'] for s in stats),
                     max_abs_t_error_s=max(s['dt_err'] for s in stats),max_abs_state_error=max(s['f_err'] for s in stats),
                     max_abs_action_error=max(s['a_err'] for s in stats),verified_actions_sha256=E,verified_jpeg_sha256=N,
                     adjacent_in_episode_pairs=N-E)
        with tmp.open('rb') as f:
            h=hashlib.sha256()
            for block in iter(lambda:f.read(1<<22),b''):h.update(block)
            audit['images_sha256']=h.hexdigest()
        tmp.replace(HERE/'images.npy')
        audit.update(status='complete',seconds=round(time.monotonic()-t0,2))
        publish(audit)
        print(json.dumps(audit,ensure_ascii=False))
    except BaseException as err:
        audit.update(status='failed',error=repr(err))
        publish(audit)
        raise


if __name__=='__main__':
    if hasattr(os,'sched_setaffinity'):
        os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[-4:])
    main()
