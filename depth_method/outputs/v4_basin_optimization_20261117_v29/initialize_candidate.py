"""Create a separate front-free basin candidate, keeping every frozen parent."""
import hashlib,json,shutil
from pathlib import Path
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
P=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v27';C=P.with_name('rgbd-v4-target-centered-v29')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
assert not C.exists()
protected={str((P/'source'/n).relative_to(ROOT)):sha(P/'source'/n) for n in json.loads((P/'source_sha256.json').read_text())}
for p in (ROOT/'classroom_scene/current_evaluation.json',ROOT/'depth_method/v4_final_selection.json',
    ROOT/'depth_method/outputs/v4_basin_local_20261117_v28/index.html',P/'source_sha256.json',P/'release.json'):
    protected[str(p.relative_to(ROOT))]=sha(p)
write(OUT/'protected_before.json',protected)
shutil.copytree(P,C,symlinks=True)
for name in ('run.py','run_sim62.py','check.py'):
    p=C/name;p.write_text(p.read_text().replace('v27','v29').replace("with_name('rgbd-v4-target-centered-v26')","with_name('rgbd-v4-target-centered-v27')"))
S=C/'source/depth_method';cfg=json.loads((S/'config/femto_depth_v4_target_centered_v27.json').read_text())
cfg['revision']=cfg['implementation_revision']=cfg['v4']['revision']='rgbd-v4-target-centered-dev-v29'
cfg['v4']['arrival_protocol']='category_specific_front_or_basin_center_v1'
cfg['operable'].update(basin_front_free=True,basin_target_prompt='black container')
cfg['semantic_experiment']['target_prompts']['sink']=['black container']
write(S/'config/femto_depth_v4_target_centered_v29.json',cfg)
(S/'rgbd_v4/basin_config.py').write_text('from .transfer_observation_config import PROFILE as PARENT_PROFILE, SETTINGS as PARENT_SETTINGS\n'
    'REVISION="rgbd-v4-target-centered-dev-v29"\n'
    'PROFILE=dict(PARENT_PROFILE,revision=REVISION,arrival_protocol="category_specific_front_or_basin_center_v1")\n'
    'SETTINGS=dict(PARENT_SETTINGS,basin_front_free=True,basin_target_prompt="black container")\n')
policy=(S/'rgbd_v4/transfer_observation_policy.py').read_text().replace('TransferObservationPolicy','BasinPolicy').replace('v27','v29')
policy=policy.replace('from .workarea_view import WorkareaViewTrack','from .workarea_view import WorkareaViewTrack\nfrom .basin_track import BasinTrack')
policy=policy.replace('self.target=WorkareaViewTrack(self.config,self.category,self.adapter,self.odometry)',
    "self.target=(BasinTrack if self.category=='sink' else WorkareaViewTrack)(self.config,self.category,self.adapter,self.odometry)")
policy=policy.replace('self.transfer_required=self.leg>0',"self.transfer_required=self.leg>0 or self.category=='sink'")
policy=policy.replace("return SurfaceEdgeReference(self.config,self.adapter,self.odometry)","return NoBasinEdge()")
for old,new in [('def update_semantics(', 'def _front_update_semantics('),('def _align(', 'def _front_align('),
    ('def _travel(', 'def _front_travel('),('def _update_transfer_observation(', 'def _front_update_transfer_observation('),
    ('def _select_transfer_observation(', 'def _front_select_transfer_observation(')]:
    assert policy.count(old)==1,(old,policy.count(old));policy=policy.replace(old,new)
policy=policy.replace("if np.linalg.norm(center[:2]-pose[:2])>self.op['transfer_observation_radius_m']:",
    "if np.linalg.norm(center[:2]-pose[:2])>self.op['transfer_observation_radius_m']+(self.op['clipped_view_lateral_limit_m'] if self.category=='sink' else 0.):")
(S/'rgbd_v4/basin_policy.py').write_text(policy)
for name in ('rgbd_v4/configuration.py','rgbd_v4/receiver.py','rgbd_v2/plane_navigation.py'):
    p=S/name;old="'rgbd-v4-target-centered-dev-v27')";assert old in p.read_text()
    p.write_text(p.read_text().replace(old,"'rgbd-v4-target-centered-dev-v27','rgbd-v4-target-centered-dev-v29')"))
for name,start,end in (
    ('rgbd_v4/operable_config.py',"    if nav['revision']=='rgbd-v4-target-centered-dev-v27':","    if nav['revision']=='rgbd-v4-target-centered-dev-v26':"),
    ('femto_dev/stage2_nav3d.py',"            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v27':","            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v26':"),
    ('scripts/run_femto_nav3d_native.py',"                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v27':","                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v26':")):
    p=S/name;old=p.read_text();block=old[old.index(start):old.index(end)]
    new=block.replace('v27','v29').replace('transfer_observation_config','basin_config').replace('transfer_observation_policy','basin_policy').replace('TransferObservationPolicy','BasinPolicy')
    p.write_text(old.replace(start,new+start))
write(OUT/'initialization.json',dict(parent=str(P.relative_to(ROOT)),candidate=str(C.relative_to(ROOT)),
    old_candidate_modified=False,navigation_runs=0,prompt_fixed_before_holdout='black container'))
print(C)
