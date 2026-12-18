"""CPU-only B1 audit. Run inside this folder using the same Python as the suite.

    python -B audit_new.py
    python -B audit_new.py --run ../../runs/another_b1_run [--profile yaw_speed]

The default source is ../../runs/b1_il_20261216_r1_speed. The source and the
training set are read-only. The script only reads episode files after result.json
appears and may be run again as more episodes finish. It produces in this folder
<run>.audit.json and <run>.success.npz, atomically replacing its own prior snapshot.
The NPZ contains only validated successes with an explicit terminal done. It is
empty if none qualified. The final done row has action_valid=False. Use that row
for stopping only, mask it out of joint or motion losses, and never cross an
episode_offset boundary while constructing windows. rgb_relpath is relative to
the run root. RGB paths and hashes are stored instead of duplicating the images.
No merit is claimed for a failed or incomplete rollout. The JSON distinguishes
failed tasks from corrupt samples, simulator errors, pending runs and exclusions.
Timestamps are from the observation logs, not a second, independent camera clock.
Expert parameters inferred from a seed assume no individual B1_* overrides. An
explicit profile must match the original run. Unknown policies default to no inference.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEFAULT = REPO / 'runs' / 'b1_il_20261216_r1_speed'
sys.path.insert(0, str(REPO))
import cv2
import numpy as np
from training.b1_common import frame_features, action_target
from kitchen_eval.catalog import recorded_catalog
from kitchen_eval.suite_report import read_episode
from kitchen_eval.suite_episode import validate_action, file_sha

PROFILES = ('yaw_only','yaw_speed','yaw_tight','safe_v1')
EXPERT_SHA = 'fcaa10b337d8f8af999dfb2682ae008be39b076d757990765020539bc8720ae3'


def require(cond, why):
    if not cond:
        raise ValueError(why)


def load(f):
    return json.loads(f.read_bytes())


def params(seed, profile):
    if not profile:
        return None
    # Match the exact call order of policies/b1_expert_variants.py, lines 21-64.
    rng = np.random.default_rng(seed)
    rng.random(7)
    yaw = rng.uniform(-2.,2.)
    speed = rng.uniform(.88,1.12)
    carry = rng.uniform(6.4,8.4)
    extra = [rng.uniform(0,x) for x in (.030,.008,.006)] if profile=='safe_v1' else [0.]*3
    if profile in ('yaw_only','yaw_tight'):
        speed,carry = 1.,7.
    if profile=='yaw_tight':
        yaw = rng.uniform(-1.,1.)
    return dict(base_dx=0.,base_dy=0.,base_dyaw_deg=yaw,speed_scale=speed,
                carry_seconds=carry,drop_dx=extra[0],drop_dy=0.,rise_dz=extra[1],clear_dz=extra[2])


def tip_evidence(path):
    counts=Counter()
    last=-1.
    first_contact=None
    with gzip.open(path/'physics.jsonl.gz','rt') as source:
        for line in source:
            p=json.loads(line)
            t=p['t']; facts=p['facts']
            require(t>=last,'non-monotone physics log')
            parents={b for a,b in facts['support'] if a=='BowlSmall'}
            if 'BowlSmall' in facts['hands']['left']:
                counts['both_left_fingers']+=1
                if first_contact is None: first_contact=t
            if parents=={'TableA'}: counts['only_table_A']+=1
            if 'TableA' in parents and len(parents)>1: counts['shared_table_A']+=1
            counts['logged_samples']+=1
            last=t
    return dict(first_left_grasp_s=first_contact,physics_end_s=last,logged_counts=dict(counts),
                final_small_bowl_support=sorted(parents))


def inspect(root, cfg, task, path, entry):
    seed=entry['seed']
    eid=f"{cfg['run_id']}/B1/{seed}"
    m=load(path/'manifest.json')
    result=load(path/'result.json')
    entry.update(episode_id=eid,recorded_success=result['final']['success'],
                 final=result['final'],reason=result['reason'],decisions=result['decisions'],
                 receipt_sha256=file_sha(path/'result.json'),manifest_sha256=file_sha(path/'manifest.json'),
                 evidence_sha256=result['evidence_sha256'])
    # Score replay uses the run's recorded task specification and independently
    # verifies the three evidence hashes, observation IDs, steps and RGB hashes.
    result, _, records = read_episode(path,task,seed,fingerprint=cfg['fingerprint'],episode_id=eid,detail=True)
    require(m['control_hz']==cfg['control_hz'] and m['model']==cfg['model_name'],'wrong policy or rate')
    require(m['settle_seconds']==cfg['settle_seconds'],'settle duration')
    require(m['model_episode_id']==hashlib.sha256(eid.encode()).hexdigest(),'model episode identity')
    entry.update(score_replayed=True,hashes_verified=True)
    n=len(records)
    f=np.empty((n,24),np.float32); a=np.empty((n,22),np.float32)
    previous=None
    rng=random.Random(seed)
    times=[]; paths=[]; hashes=[]; dims=set()
    max_dt=0.; blank=0; repeats=0
    for i,r in enumerate(records):
        ob=r['observation']; act=r['action']
        require(ob['previous_action']==previous and ob['reset']==(i==0),f'previous action/reset at {i}')
        require(ob['step_seed']==rng.randrange(2**31),f'step seed at {i}')
        require(ob['joint_names']==m['joint_names'] and ob['joint_limits']==m['joint_limits'],f'joint schema at {i}')
        require(ob['rgb_encoding']=='jpeg' and ob['protocol']==m['protocol'],f'format at {i}')
        require(ob['dt']==1./m['control_hz'] and np.isfinite(ob['t']),f'invalid dt at {i}')
        max_dt=max(max_dt,abs(i/m['control_hz']-ob['t']))
        require(i==n-1 or not act['done'],f'premature terminal at {i}')
        validate_action(act,ob['joints'],m['joint_limits'])
        f[i]=frame_features(ob)
        a[i]=action_target(ob,act)
        image=path/r['image']
        frame=cv2.imread(str(image),cv2.IMREAD_COLOR)
        require(frame is not None and frame.size>0 and frame.ndim==3 and frame.shape[2]==3,f'JPEG at {i}')
        dims.add(frame.shape)
        blank+=int(frame.max()==frame.min())
        repeats+=int(bool(hashes) and r['sha256']==hashes[-1])
        times.append(ob['t']); paths.append(str(image.relative_to(root))); hashes.append(r['sha256'])
        previous=act
    require(np.isfinite(f).all() and np.isfinite(a).all(),'nonfinite state or action')
    require(max_dt<1e-7,'observation time offset')
    require((result['reason']=='model_done')==bool(previous['done']),'inconsistent stop reason')
    require(np.allclose(records[0]['observation']['joints'],m['initial_q'],atol=1e-6,rtol=0.),'initial position')
    require(np.allclose(records[0]['observation']['base_pose'],m['initial_base'],atol=1e-6,rtol=0.),'initial base')
    entry.update(t_observation_last_s=times[-1],duration_with_settle_s=result['final']['t'],hz=m['control_hz'],
                 max_abs_clock_error_s=max_dt,rgb_shapes_hwc=sorted(dims),jpeg_verified=n,
                 unique_jpegs=len(set(hashes)),adjacent_repeats=repeats,constant_images=blank,
                 previous_action_pairs=n-1,finite_state_actions=True,stop_on_last=bool(previous['done']),
                 normalized_state_action_sha256=hashlib.sha256(f.tobytes()+a.tobytes()).hexdigest(),
                 **tip_evidence(path))
    require(len(dims)==1 and not blank,'changing RGB dimensions or constant frame')
    require(abs(entry['physics_end_s']-result['final']['t'])<1e-7,'physics end time')
    entry['status']='success' if result['final']['success'] else 'task_failure'
    entry['qualified']=entry['status']=='success' and bool(previous['done'])
    if entry['status']=='success' and not entry['qualified']:
        entry['exclusion']='missing explicit terminal stop'
    if entry['qualified']:
        return f,a,times,paths,hashes


def publish(path,fn):
    with tempfile.NamedTemporaryFile(dir=HERE,prefix='.'+path.name,delete=False) as temp:
        try:
            fn(temp)
            temp.flush()
            os.fsync(temp.fileno())
            os.replace(temp.name,path)
        except BaseException:
            Path(temp.name).unlink(missing_ok=True)
            raise


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--run',type=Path,default=DEFAULT)
    arg.add_argument('--profile',choices=['auto','none',*PROFILES],default='auto')
    args=arg.parse_args()
    cv2.setNumThreads(1)
    root=args.run.resolve()
    cfg=load(root/'run.json')
    task=recorded_catalog(cfg)['B1']
    seeds=cfg['seeds']
    require('B1' in cfg['tasks'] and len(seeds)==len(set(seeds)), 'expected a B1 run with unique integer seeds')
    profile=args.profile
    if profile=='auto':
        profile=next((p for p in PROFILES if p in cfg['model_name']),None) if cfg.get('model_source_sha256')==EXPERT_SHA else None
    if profile=='none': profile=None
    meta=dict(run=str(root),run_id=cfg['run_id'],model=cfg['model_name'],model_source_sha256=cfg.get('model_source_sha256'),
              fingerprint=cfg['fingerprint'],environment_hash=cfg.get('environment_hash'),task='B1',criteria=task['criteria'],
              profile=profile,profile_basis='seed-derived defaults only, no env overrides assumed; not measured',
              camera_basis='JPEG bound to the current pre-action observation by name and hash. No independent exposure times.',
              action_basis='same-step logged actions. Mask the final done-only row using action_valid.',
              script_sha256=file_sha(Path(__file__)),episodes=[])
    good=[]; kept=[]
    for seed in seeds:
        path=root/'episodes'/'B1'/str(seed)
        row=dict(seed=seed,path=str(path.relative_to(root)),profile=profile,estimated_params=params(seed,profile),qualified=False)
        meta['episodes'].append(row)
        if not (path/'result.json').is_file():
            row['status']='simulator_error' if (path/'error.json').is_file() else 'pending'
            continue
        try:
            sample=inspect(root,cfg,task,path,row)
            if sample is not None:
                row['packed_index']=len(good)
                good.append(sample); kept.append(seed)
        except Exception as err:
            row.update(status='invalid',error=f'{type(err).__name__}: {err}')
    lengths=np.array([len(r[0]) for r in good],dtype=np.int64)
    offsets=np.concatenate(([0],np.cumsum(lengths)))
    x=np.vstack([r[0] for r in good]) if good else np.empty((0,24),np.float32)
    y=np.vstack([r[1] for r in good]) if good else np.empty((0,22),np.float32)
    data=dict(features=x,actions=y,episode_offset=offsets,episode_lengths=lengths,
              episode_index=np.repeat(np.arange(len(good),dtype=np.int64),lengths),
              episode_seed=np.asarray(kept,dtype=np.int64),seeds=np.repeat(np.asarray(kept,dtype=np.int64),lengths),
              action_valid=(y[:,21]==0),t=np.array([t for g in good for t in g[2]],np.float64),
              rgb_relpath=np.array([p for g in good for p in g[3]],dtype='U'),
              rgb_sha256=np.array([s for g in good for s in g[4]],dtype='U64'))
    binary=HERE/(root.name+'.success.npz'); report=HERE/(root.name+'.audit.json')
    publish(binary,lambda f:np.savez_compressed(f,**data))
    with np.load(binary,allow_pickle=False) as z:
        for name,value in data.items():
            require(np.array_equal(z[name],value),f'round-trip {name}')
    counts=Counter(e['status'] for e in meta['episodes'])
    meta.update(counts=dict(counts),n_expected=len(seeds),qualified=len(good),packed_steps=len(x),
                motion_targets=int(data['action_valid'].sum()),npz=binary.name,npz_sha256=file_sha(binary))
    publish(report,lambda f:f.write((json.dumps(meta,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode()))
    for e in meta['episodes']:
        print(e['seed'],e['status'],e.get('decisions'),e.get('error',''))
    print(report.name,binary.name,dict(counts),len(good),'qualified',len(x),'steps')
    return 1 if counts['invalid'] or counts['simulator_error'] else 0


if __name__=='__main__':
    raise SystemExit(main())
