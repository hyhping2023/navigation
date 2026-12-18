"""Independent original-state counterfactuals, never a replacement trajectory."""
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image

OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
PARENT=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v27'
CASE=ROOT/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v27_20261117_v1/runs/kitchen20_12'
sys.path[:0]=[str(PARENT/'source/depth_method'),str(PARENT/'source/our_method')]
from femto_dev.navigation import NativeFrame
from femto_dev.stage2_slam import compose,inverse,relative
from rgbd_v4.dual_map import DualRayMap
from rgbd_v4.view_refresh_policy import ViewReverseChecker
from rgbd_v4.workarea_view import WorkareaViewTrack
from rgbd_v4.workarea_control import WorkareaControl
from rgbd_v4.policy import TargetCenteredPolicy
from rgbd_v4.surface_edge import StoppedEdge, SurfaceEdgeReference
from local_policy import BasinLocalPolicy

read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def plain(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    raise TypeError(type(v).__name__)
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,default=plain)+'\n')

class LoggedGraph:
    def update(self,row):
        d=row['slam'];self.correction_revision=d['correction_revision']
        self.map_from_odom=np.asarray(d['map_from_odom'])
        self.maps=np.asarray(d['keyframe_map_poses']).reshape(-1,3)
        self.odoms=np.asarray(d['keyframe_odom_poses']).reshape(-1,3)
        self.anchor_id=max(0,len(self.maps)-1)
        self.navigation_pivot_diagnostic=row['v4']['pivot_reference']
        self.stationary_rotation=bool(self.navigation_pivot_diagnostic.get('enabled'))
        self.translation_handover_diagnostic=d.get('v4_translation_handover',{})
    def source_pose(self,a,p):return compose(inverse(self.map_from_odom),compose(self.maps[a],relative(self.odoms[a],p)))
    def translation_handover_ready(self,frame):return self.translation_handover_diagnostic.get('ready',False)

def poll_entry(track,graph,row,frame,detections,window):
    track.view_refresh_allowed_since_s=window
    source=SimpleNamespace(frame=frame,anchor=graph.anchor_id,
        odom_pose=tuple(row['estimated_pose_se2']),task_epoch=1,category='sink')
    result=dict(source=source,detections=detections,relevance_scores={})
    owner=SimpleNamespace(semantic_worker=SimpleNamespace(poll=lambda:[result]),
        v3=track.config['development']['stage2_navigation']['v3'],
        atlas=SimpleNamespace(observe=lambda *a:None,coverage=lambda *a:[]),
        epoch=1,category='sink',target=track,bearing_guide=SimpleNamespace(observe=lambda *a:None),
        odometry=graph,semantic_records=[],semantic_last_submission=frame.time_s)
    before=None if track.fix is None else track.fix['sequence']
    TargetCenteredPolicy.update_semantics(owner,frame,np.asarray(row['estimated_pose_se2']))
    return dict(sequence=frame.sequence,time_s=frame.time_s,detections=len(detections),
        source_sequence=None if track.fix is None else track.fix['sequence'],
        committed=track.fix is not None and track.fix['sequence']!=before,
        association=copy.deepcopy(track.association_diagnostics),
        center=None if track.fix is None else track.center().copy(),
        live=track.live(np.asarray(row['estimated_pose_se2']),frame.time_s))

def reset_probe(p,track,row):
    p.target=track;p.stage=2;p.phase='transit';p.category='sink';p.leg=1
    p.current_applied=np.asarray(row['receiver_applied_vw']);p._local_stamp=row['observation_time_s']
    p.transit_path=None;p.transit_role=None;p._signed_path=None;p._reverse_route=False
    p.route_tracking=None;p._lease_cache=None;p.recovery.reset();p.committed_staging=None
    p.view_reposition_required=False;p.staging_gap_floor=p.op['staging_gap_floor_m']
    p.staging_candidates_diagnostic=[]

def main():
    assert read(OUT/'inference_validation.json')['completed']
    rows=list(map(json.loads,(CASE/'decisions.jsonl').open()))
    config=read(CASE/'derived_config.json');p=BasinLocalPolicy(config,'board');graph=LoggedGraph()
    p.odometry=graph;p.grid=DualRayMap(config,graph)
    p.checker=ViewReverseChecker(p.grid,p.settings['depth_v2'])
    tracks={name:WorkareaViewTrack(config,'sink',p.adapter,graph) for name in ('faucet','basin')}
    sources={str((CASE/n).relative_to(ROOT)):sha(CASE/n) for n in ('derived_config.json','decisions.jsonl')}
    records={name:[] for name in tracks};probes=[];observation_probes=[];map_checks=[]
    window=None;start=time.monotonic();stop_checkpoint=97.8
    checkpoints={788,990,1020,1050,1080};pending_commit_probe=set()
    # Additional probes are chosen mechanically: the next frame after a new
    # stopped basin commit. They do not reuse its future as an action outcome.
    write(OUT/'probe_protocol.json',dict(fixed_checkpoints=sorted(checkpoints),
        additional='next original frame after each stopped basin commit',
        input='original estimated poses, original feedback, causal depth map only',
        models='77 newly inferred fixed-prompt basin masks; original archived faucet masks',
        actual_new_actions_executed=False,simulation_closed_loop=False))
    try:
        for seq,row in enumerate(rows):
            graph.update(row);pose=np.asarray(row['estimated_pose_se2']);stamp=row['observation_time_s']
            rgbp=CASE/'rgb'/f'{seq:06d}.png';dp=CASE/'depth_f32'/f'{seq:06d}.npy'
            for path in (rgbp,dp):sources[str(path.relative_to(ROOT))]=sha(path)
            frame=NativeFrame(np.asarray(Image.open(rgbp).convert('RGB')),np.load(dp),stamp,stamp,stamp,seq)
            p.grid.focus_tiles={tuple(t) for t in row['map'].get('focus_tiles_at_integration',[])}
            if row['tracking']['tracked']:p.grid.integrate(p.adapter.aligned_depth_grid(frame),pose)
            p.checker.anchor=None if row['prior_anchor_se2'] is None else np.asarray(row['prior_anchor_se2'])
            p.checker.startup_rotation=False;p.checker.exit_enabled=False
            stopped=bool(np.max(abs(np.asarray(row['receiver_applied_vw'])))<=.005)
            window=(stamp if window is None else window) if stopped else None
            if row['goal_category']=='sink':
                for name,track in tracks.items():
                    response=(OUT/'inference'/f'{seq:06d}.npz') if name=='basin' else (CASE/'inference'/f'{seq:06d}.response.npz')
                    if not response.exists():continue
                    sources[str(response.relative_to(ROOT))]=sha(response)
                    with np.load(response) as d:ds=[dict(mask=m.copy(),score=float(s)) for m,s in zip(d['masks'],d['scores'])]
                    # An explicit observation checkpoint begins at 97.8 s,
                    # independent of the preceding 97.7 s stopped snapshot.
                    since=max(window,stop_checkpoint) if window is not None and stamp>=stop_checkpoint else window
                    record=poll_entry(track,graph,row,frame,ds,since)
                    record['original_stopped']=stopped;record['window_s']=since
                    records[name].append(record)
                    if name=='basin' and record['committed']:pending_commit_probe.add(seq+1)
            if seq in checkpoints or seq in pending_commit_probe:
                circle=p._refresh_circle()
                snap=CASE/'maps'/f'{seq:06d}.npz'
                if snap.exists():
                    with np.load(snap) as d:
                        flags=p.grid.layers();checks=dict(
                            occupied_equal=np.array_equal(flags[1],d['single_occupied']),
                            free_equal=np.array_equal(flags[0],d['single_free']),
                            origin_equal=np.array_equal(p.grid.origin,d['origin']))
                    map_checks.append(dict(sequence=seq,checks=checks,passed=all(checks.values())))
                if seq==788:
                    for name,track in tracks.items():
                        if track.fix is None:continue
                        reset_probe(p,track,row)
                        p.transfer_source=copy.deepcopy(track.region)
                        p.transfer_source.update(sequence=track.fix['sequence'],time_s=track.fix['time_s'])
                        selected=p._select_transfer_observation(frame,pose)
                        observation_probes.append(dict(target=name,sequence=seq,selected=selected,
                            target_center=track.center(),point=p._transfer_point() if selected else None,
                            path=p.transit_path,candidates=copy.deepcopy(p.transfer_candidates)))
                for name,track in tracks.items():
                    if track.fix is None:continue
                    reset_probe(p,track,row)
                    # Cross target identity with the exact old front geometry.
                    # This isolates dependency removal; it is NOT a claim that
                    # a new basin front detector produced this old reference.
                    ed=copy.deepcopy(row['v4']['workarea_edge'])
                    for key in ('normal','tangent','point'):
                        if key in ed:ed[key]=np.asarray(ed[key])
                    if ed.get('valid') or 'normal' in ed:
                        p.edge=SimpleNamespace(current=lambda ed=ed:ed)
                        chosen=WorkareaControl._select_endpoint_dock(p,frame,pose)
                        probes.append(dict(sequence=seq,time_s=stamp,target_name=name,mode='old_front_fixed',
                            selected=chosen,path=p.transit_path,source_sequence=track.fix['sequence'],
                            reference='original v27 measured front held fixed for controlled component comparison',
                            target=track.center(),live=track.live(pose,stamp),
                            candidates=copy.deepcopy(p.staging_candidates_diagnostic)))
                    reset_probe(p,track,row)
                    p.edge=SimpleNamespace(current=lambda:(_ for _ in ()).throw(AssertionError('front accessed')))
                    command,reason=p.probe_travel(frame,pose,stopped)
                    travel=copy.deepcopy(p.transit_path)
                    candidates=copy.deepcopy(p.staging_candidates_diagnostic)
                    gate=copy.deepcopy(p.transit_clearance_diagnostic)
                    p.stage=3;p.phase='entry_turn';p._lease_cache=None
                    visual=p.probe_visual(frame,pose)
                    probes.append(dict(sequence=seq,time_s=stamp,target_name=name,mode='front_free',
                        selected=travel is not None,path=travel,source_sequence=track.fix['sequence'],
                        center=track.center(),candidates=candidates,command=command,reason=reason,
                        command_certificate=gate,visual=visual,
                        no_action_executed=True))
                write(OUT/'local_probe_progress.json',dict(causal_frames=seq+1,probes=probes,
                    observation_probes=observation_probes,map_checks=map_checks))
                print(json.dumps(dict(checkpoint=seq,probes=len(probes),elapsed_s=time.monotonic()-start)),flush=True)
            if seq%200==0:print(json.dumps(dict(causal_frames=seq+1,elapsed_s=time.monotonic()-start)),flush=True)
        report=dict(completed=True,scope='Local original-state components only; no new trajectory or navigation score',
            source_frames=len(rows),model_calls=read(OUT/'inference_validation.json')['requests'],navigation_runs=0,
            actual_motion_executed=False,GT_or_future_map_input=False,
            same_maps_passed=bool(map_checks) and all(r['passed'] for r in map_checks),
            map_checks=map_checks,observations=records,probes=probes,observation_probes=observation_probes,
            near_checkpoint_start_s=stop_checkpoint,original_motion_diverges_after_s=99.8,
            limitations=['Original future snapshots are independent original states, not consequences of new commands.',
                'Localization is replayed from logged estimates, not re-estimated.',
                'No native physics, fresh camera rendering, real-time or hardware acceptance.',
                'Old front held fixed for factorial comparison; no new basin front was inferred.'],
            inputs_sha256=sources,prototype_sha256=sha(OUT/'local_policy.py'),elapsed_s=time.monotonic()-start)
        write(OUT/'local_experiment.json',report)
        print(json.dumps(dict(completed=True,probes=len(probes),map_checks=map_checks,
            basin_commits=[r['sequence'] for r in records['basin'] if r['committed']]),default=plain),flush=True)
    finally:p.shutdown()

if __name__=='__main__':main()
