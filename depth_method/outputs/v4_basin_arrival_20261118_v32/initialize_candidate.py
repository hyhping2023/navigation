"""Separate current identity age from retained complete basin geometry age."""
import hashlib,json,shutil
from pathlib import Path
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
P=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v31';C=P.with_name('rgbd-v4-target-centered-v32')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
assert not C.exists();write(OUT/'protected_before.json',{str(p.relative_to(ROOT)):sha(p) for p in P.rglob('*') if p.is_file()})
shutil.copytree(P,C,symlinks=True)
for name in ('run.py','run_sim62.py','check.py'):
    p=C/name;p.write_text(p.read_text().replace('v31','v32').replace("with_name('rgbd-v4-target-centered-v30')","with_name('rgbd-v4-target-centered-v31')"))
S=C/'source/depth_method';cfg=json.loads((S/'config/femto_depth_v4_target_centered_v31.json').read_text())
cfg['revision']=cfg['implementation_revision']=cfg['v4']['revision']='rgbd-v4-target-centered-dev-v32'
write(S/'config/femto_depth_v4_target_centered_v32.json',cfg)
(S/'rgbd_v4/basin_arrival_config.py').write_text('from .basin_pose_config import PROFILE as PARENT_PROFILE, SETTINGS\n'
    'REVISION="rgbd-v4-target-centered-dev-v32"\nPROFILE=dict(PARENT_PROFILE,revision=REVISION)\n')
policy=(S/'rgbd_v4/basin_pose_policy.py').read_text().replace('BasinPosePolicy','BasinArrivalPolicy').replace('v31','v32')
policy=policy.replace('from .basin_plane import fit_basin_orientation',
    'from .basin_plane import fit_basin_orientation\nfrom .basin_arrival import basin_arrival,BasinConfirmation\nfrom .approach import Confirmation')
needle='        self.basin_orientation_source=None;self.basin_staging_reached=False'
assert policy.count(needle)==2
before,after=policy.split(needle,1)
policy=before+needle+"\n        self.confirmation=(BasinConfirmation if self.category=='sink' else Confirmation)(self.v4)"+after
needle='        self.arrival_result=arrival(live,gap,self.v4)';assert policy.count(needle)==1
policy=policy.replace(needle,"        self.arrival_result=basin_arrival(live,gap,self.v4,self.op['local_entry_reference_max_s'])")
policy=policy.replace("self.arrival_result.update(surface_normal_checked=False,arrival_protocol='visible_target_center_and_gap_v1')",
    "self.arrival_result.update(surface_normal_checked=False,arrival_protocol='complete_reference_with_current_identity_and_depth_v1')")
(S/'rgbd_v4/basin_arrival_policy.py').write_text(policy)
for name in ('rgbd_v4/configuration.py','rgbd_v4/receiver.py','rgbd_v2/plane_navigation.py'):
    p=S/name;old="'rgbd-v4-target-centered-dev-v31')";assert old in p.read_text()
    p.write_text(p.read_text().replace(old,"'rgbd-v4-target-centered-dev-v31','rgbd-v4-target-centered-dev-v32')"))
for name,start,end in (
    ('rgbd_v4/operable_config.py',"    if nav['revision']=='rgbd-v4-target-centered-dev-v31':","    if nav['revision']=='rgbd-v4-target-centered-dev-v30':"),
    ('femto_dev/stage2_nav3d.py',"            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v31':","            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v30':"),
    ('scripts/run_femto_nav3d_native.py',"                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v31':","                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v30':")):
    p=S/name;text=p.read_text();block=text[text.index(start):text.index(end)]
    new=block.replace('v31','v32').replace('basin_pose_config','basin_arrival_config').replace('basin_pose_policy','basin_arrival_policy').replace('BasinPosePolicy','BasinArrivalPolicy')
    p.write_text(text.replace(start,new+start))
write(OUT/'initialization.json',dict(parent=str(P.relative_to(ROOT)),candidate=str(C.relative_to(ROOT)),
    reason='Actual v30 has fresh partial-mask depth identity but source-age arrival veto and same-geometry source confirmation prevent stopping',
    new_numeric_configuration_parameters=0,navigation_runs=0,ongoing_v30_unchanged=True,
    v31_pose_improvement_inherited_but_never_run_separately=True))
print(C)
