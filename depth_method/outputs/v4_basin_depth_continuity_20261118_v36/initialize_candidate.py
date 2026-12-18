import hashlib,json,shutil
from pathlib import Path
O=Path(__file__).resolve().parent;R=O.parents[2];P=R/'depth_method/candidates/rgbd-v4-target-centered-v35';C=P.with_name('rgbd-v4-target-centered-v36')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
assert not C.exists();write(O/'protected_before.json',{str(p.relative_to(R)):sha(p) for p in P.rglob('*') if p.is_file()});shutil.copytree(P,C,symlinks=True)
for name in ('run.py','run_sim62.py','check.py'):
 p=C/name;p.write_text(p.read_text().replace('v35','v36').replace("with_name('rgbd-v4-target-centered-v34')","with_name('rgbd-v4-target-centered-v35')"))
S=C/'source/depth_method';cfg=json.loads((S/'config/femto_depth_v4_target_centered_v35.json').read_text());cfg['revision']=cfg['implementation_revision']=cfg['v4']['revision']='rgbd-v4-target-centered-dev-v36';write(S/'config/femto_depth_v4_target_centered_v36.json',cfg)
(S/'rgbd_v4/basin_depth_config.py').write_text('from .basin_sim_config import PROFILE as PARENT_PROFILE, SETTINGS\nREVISION="rgbd-v4-target-centered-dev-v36"\nPROFILE=dict(PARENT_PROFILE,revision=REVISION)\n')
t=(S/'rgbd_v4/basin_sim_policy.py').read_text().replace('BasinSimPolicy','BasinDepthContinuityPolicy').replace('v35','v36').replace('from .basin_front_track import BasinFrontTrack','from .basin_depth_track import BasinDepthTrack').replace('(BasinFrontTrack if','(BasinDepthTrack if')
a=t.index('    def _travel(self,frame,pose,stopped):');t=t[:a]+t[a:].replace('self.target.live(pose,frame.time_s)','self.target.live_with_depth(frame,pose)');t=t.replace("arrival_protocol='complete_reference_with_current_identity_and_depth_v1'","arrival_protocol='complete_reference_with_current_semantic_or_registered_depth_continuity_v2'")
(S/'rgbd_v4/basin_depth_policy.py').write_text(t)
for name in ('rgbd_v4/configuration.py','rgbd_v4/receiver.py','rgbd_v2/plane_navigation.py'):
 p=S/name;t=p.read_text();old="'rgbd-v4-target-centered-dev-v35')";assert old in t;p.write_text(t.replace(old,"'rgbd-v4-target-centered-dev-v35','rgbd-v4-target-centered-dev-v36')"))
for name,start,end in (
 ('rgbd_v4/operable_config.py',"    if nav['revision']=='rgbd-v4-target-centered-dev-v35':","    if nav['revision']=='rgbd-v4-target-centered-dev-v34':"),
 ('femto_dev/stage2_nav3d.py',"            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v35':","            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v34':"),
 ('scripts/run_femto_nav3d_native.py',"                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v35':","                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v34':")):
 p=S/name;t=p.read_text();block=t[t.index(start):t.index(end)];new=block.replace('v35','v36').replace('basin_sim_config','basin_depth_config').replace('basin_sim_policy','basin_depth_policy').replace('BasinSimPolicy','BasinDepthContinuityPolicy');p.write_text(t.replace(start,new+start))
write(O/'initialization.json',dict(parent=str(P.relative_to(R)),candidate=str(C.relative_to(R)),reason='Static same-basin registered-depth continuity after the complete stopped reference; retain semantic ages separately, no per-second redetection requirement when actual measured surface remains visible.',new_numeric_parameters=0,navigation_runs=0,parent_run_not_modified=True))
