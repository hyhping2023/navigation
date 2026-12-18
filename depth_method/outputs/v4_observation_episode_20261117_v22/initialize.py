import hashlib,json,shutil
from pathlib import Path
O=Path(__file__).resolve().parent;R=O.parents[2];P=R/'depth_method/candidates/rgbd-v4-target-centered-v21';C=P.with_name('rgbd-v4-target-centered-v22')
run=R/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v21_20261117_v1'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
protected=json.loads((run/'protected_before.json').read_text())
# Record current authorized registry rather than the pre-v21 value.
protected={n:sha(R/n) for n in protected}
for p in list(run.glob('*'))+list((run/'runs/kitchen20_12').glob('*'))+list((run/'deadlock_analysis_20261117_v1').glob('*')):
 if p.is_file():protected[str(p.relative_to(R))]=sha(p)
for p in P.rglob('*'):
 if p.is_file() and not p.is_symlink():protected[str(p.relative_to(R))]=sha(p)
(O/'protected_before.json').write_text(json.dumps(protected,indent=2)+'\n')
shutil.copytree(P,C,symlinks=True)
for name in ['run.py','run_sim62.py']:
 p=C/name;s=p.read_text().replace('v21','v22');s=s.replace("with_name('rgbd-v4-target-centered-v20')","with_name('rgbd-v4-target-centered-v21')");p.write_text(s)
S=C/'source/depth_method';cfg=S/'config/femto_depth_v4_target_centered_v21.json'
(S/'config/femto_depth_v4_target_centered_v22.json').write_text(cfg.read_text().replace('dev-v21','dev-v22'))
(S/'rgbd_v4/observation_config.py').write_text('"""Same numeric settings; observation is one bounded operation."""\nfrom .unified_config import PROFILE as PARENT_PROFILE, SETTINGS\nREVISION = "rgbd-v4-target-centered-dev-v22"\nPROFILE = dict(PARENT_PROFILE, revision=REVISION)\n')
for name in ['rgbd_v4/configuration.py','rgbd_v4/receiver.py','rgbd_v2/plane_navigation.py']:
 p=S/name;p.write_text(p.read_text().replace("'rgbd-v4-target-centered-dev-v21')","'rgbd-v4-target-centered-dev-v21','rgbd-v4-target-centered-dev-v22')"))
p=S/'rgbd_v4/operable_config.py';s=p.read_text();at="    if nav['revision']=='rgbd-v4-target-centered-dev-v21':";block=s[s.index(at):s.index("    if nav['revision']=='rgbd-v4-target-centered-dev-v20':")];s=s.replace(at,block.replace('v21','v22').replace('.unified_config','.observation_config')+at);p.write_text(s)
p=S/'femto_dev/stage2_nav3d.py';s=p.read_text();at="            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v21':";block=s[s.index(at):s.index("            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v20':")];s=s.replace(at,block.replace('v21','v22').replace('.unified_config','.observation_config')+at);p.write_text(s)
p=S/'scripts/run_femto_nav3d_native.py';s=p.read_text();at="                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v21':";block=s[s.index(at):s.index("                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v20':")];s=s.replace(at,block.replace('v21','v22').replace('rgbd_v4.unified_policy','rgbd_v4.observation_policy').replace('UnifiedWorkareaPolicy','ObservationPolicy')+at);p.write_text(s)
# A single current controller, not another stacked recovery override chain.
s=(S/'rgbd_v4/unified_policy.py').read_text().replace('UnifiedWorkareaPolicy','ObservationPolicy').replace('v21','v22').replace('from .associated_surface import SurfaceRegionTrack,AssociatedSurfaceEdge','from .associated_surface import AssociatedSurfaceEdge\nfrom .workarea_view import WorkareaViewTrack').replace('self.target=SurfaceRegionTrack(','self.target=WorkareaViewTrack(')
(S/'rgbd_v4/observation_policy.py').write_text(s)
(O/'initialization.json').write_text(json.dumps(dict(parent=str(P.relative_to(R)),candidate=str(C.relative_to(R)),protected_files=len(protected),navigation_runs=0,model_calls=0),indent=2)+'\n')
print(len(protected))
