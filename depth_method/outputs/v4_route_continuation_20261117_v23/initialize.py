"""Create an independent repair candidate; keep published and failed runs intact."""
import hashlib,json,shutil
from pathlib import Path
O=Path(__file__).resolve().parent;R=O.parents[2]
P=R/'depth_method/candidates/rgbd-v4-target-centered-v22'
C=P.with_name('rgbd-v4-target-centered-v23')
RUN=R/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v22_20261117_v1'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
protected=json.loads((RUN/'protected_before.json').read_text())
protected={n:sha(R/n) for n in protected}
for directory in (P,RUN):
 for p in directory.rglob('*'):
  if p.is_file() and not p.is_symlink() and '__pycache__' not in p.parts:
   protected[str(p.relative_to(R))]=sha(p)
(O/'protected_before.json').write_text(json.dumps(protected,indent=2)+'\n')
(O/'AGENTS_before.md').write_bytes((R/'AGENTS.md').read_bytes())
shutil.copytree(P,C,symlinks=True)
for name in ['run.py','run_sim62.py']:
 p=C/name;s=p.read_text().replace('v22','v23')
 s=s.replace("with_name('rgbd-v4-target-centered-v21')","with_name('rgbd-v4-target-centered-v22')")
 p.write_text(s)
S=C/'source/depth_method'
(S/'config/femto_depth_v4_target_centered_v23.json').write_text((S/'config/femto_depth_v4_target_centered_v22.json').read_text().replace('dev-v22','dev-v23'))
(S/'rgbd_v4/route_config.py').write_text('"""Existing numeric settings; consistent route reserve and continuation."""\nfrom .observation_config import PROFILE as PARENT_PROFILE, SETTINGS\nREVISION = "rgbd-v4-target-centered-dev-v23"\nPROFILE = dict(PARENT_PROFILE, revision=REVISION)\n')
for name in ['rgbd_v4/configuration.py','rgbd_v4/receiver.py','rgbd_v2/plane_navigation.py']:
 p=S/name;p.write_text(p.read_text().replace("'rgbd-v4-target-centered-dev-v22')","'rgbd-v4-target-centered-dev-v22','rgbd-v4-target-centered-dev-v23')"))
for name,start,end in [
 ('rgbd_v4/operable_config.py',"    if nav['revision']=='rgbd-v4-target-centered-dev-v22':","    if nav['revision']=='rgbd-v4-target-centered-dev-v21':"),
 ('femto_dev/stage2_nav3d.py',"            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v22':","            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v21':"),
 ('scripts/run_femto_nav3d_native.py',"                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v22':","                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v21':")]:
 p=S/name;s=p.read_text();block=s[s.index(start):s.index(end)]
 new=block.replace('v22','v23').replace('observation_config','route_config').replace('observation_policy','route_policy').replace('ObservationPolicy','RoutePolicy')
 p.write_text(s.replace(start,new+start))
s=(S/'rgbd_v4/observation_policy.py').read_text().replace('ObservationPolicy','RoutePolicy').replace('v22','v23')
(S/'rgbd_v4/route_policy.py').write_text(s)
(O/'initialization.json').write_text(json.dumps(dict(parent=str(P.relative_to(R)),candidate=str(C.relative_to(R)),protected_files=len(protected),navigation_runs=0,model_calls=0),indent=2)+'\n')
print(json.dumps(dict(candidate=str(C),protected_files=len(protected))))
