import hashlib,json,shutil
from pathlib import Path
O=Path(__file__).resolve().parent;R=O.parents[2];P=R/'depth_method/candidates/rgbd-v4-target-centered-v33';C=P.with_name('rgbd-v4-target-centered-v34')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
assert not C.exists();write(O/'protected_before.json',{str(p.relative_to(R)):sha(p) for p in P.rglob('*') if p.is_file()})
shutil.copytree(P,C,symlinks=True)
for name in ('run.py','run_sim62.py','check.py'):
 p=C/name;p.write_text(p.read_text().replace('v33','v34').replace("with_name('rgbd-v4-target-centered-v32')","with_name('rgbd-v4-target-centered-v33')"))
S=C/'source/depth_method';cfg=json.loads((S/'config/femto_depth_v4_target_centered_v33.json').read_text())
cfg['revision']=cfg['implementation_revision']=cfg['v4']['revision']='rgbd-v4-target-centered-dev-v34';write(S/'config/femto_depth_v4_target_centered_v34.json',cfg)
(S/'rgbd_v4/basin_front_config.py').write_text('from .basin_parked_config import PROFILE as PARENT_PROFILE, SETTINGS\nREVISION="rgbd-v4-target-centered-dev-v34"\nPROFILE=dict(PARENT_PROFILE,revision=REVISION)\n')
policy=(S/'rgbd_v4/basin_parked_policy.py').read_text().replace('BasinParkedArrivalPolicy','BasinFrontReferencePolicy').replace('v33','v34').replace('from .basin_mission_track import BasinMissionTrack','from .basin_front_track import BasinFrontTrack').replace('(BasinMissionTrack if','(BasinFrontTrack if')
needle="        self.basin_orientation_source=dict(anchor=source['anchor'],pose=source['pose'].copy(),"
assert policy.count(needle)==1
policy=policy.replace(needle,"        reference=self.target.install_front_reference(model,source)\n        if reference is not None:\n            self._transfer_event('basin_front_center_observed',frame,**reference)\n"+needle)
policy=policy.replace("angular_source='same_instance_image_bearing'","angular_source='measured_basin_front_reference_reprojected_with_current_pose'")
(S/'rgbd_v4/basin_front_policy.py').write_text(policy)
for name in ('rgbd_v4/configuration.py','rgbd_v4/receiver.py','rgbd_v2/plane_navigation.py'):
 p=S/name;old="'rgbd-v4-target-centered-dev-v33')";assert old in p.read_text();p.write_text(p.read_text().replace(old,"'rgbd-v4-target-centered-dev-v33','rgbd-v4-target-centered-dev-v34')"))
for name,start,end in (
 ('rgbd_v4/operable_config.py',"    if nav['revision']=='rgbd-v4-target-centered-dev-v33':","    if nav['revision']=='rgbd-v4-target-centered-dev-v32':"),
 ('femto_dev/stage2_nav3d.py',"            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v33':","            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v32':"),
 ('scripts/run_femto_nav3d_native.py',"                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v33':","                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v32':")):
 p=S/name;t=p.read_text();block=t[t.index(start):t.index(end)];new=block.replace('v33','v34').replace('basin_parked_config','basin_front_config').replace('basin_parked_policy','basin_front_policy').replace('BasinParkedArrivalPolicy','BasinFrontReferencePolicy');p.write_text(t.replace(start,new+start))
write(O/'initialization.json',dict(parent=str(P.relative_to(R)),candidate=str(C.relative_to(R)),reason='Use one same-frame measured basin-front extent midpoint for route and final aiming; no image-ray/median-depth mismatch.',new_numeric_parameters=0,navigation_runs=0))
print(C)
