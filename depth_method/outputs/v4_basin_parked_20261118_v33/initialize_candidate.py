"""Finish the planned parking pose before final servo; use one mission memory."""
import hashlib,json,shutil
from pathlib import Path
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
P=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v32';C=P.with_name('rgbd-v4-target-centered-v33')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
assert not C.exists();write(OUT/'protected_before.json',{str(p.relative_to(ROOT)):sha(p) for p in P.rglob('*') if p.is_file()})
shutil.copytree(P,C,symlinks=True)
for name in ('run.py','run_sim62.py','check.py'):
    p=C/name;p.write_text(p.read_text().replace('v32','v33').replace("with_name('rgbd-v4-target-centered-v31')","with_name('rgbd-v4-target-centered-v32')"))
S=C/'source/depth_method';cfg=json.loads((S/'config/femto_depth_v4_target_centered_v32.json').read_text())
cfg['revision']=cfg['implementation_revision']=cfg['v4']['revision']='rgbd-v4-target-centered-dev-v33'
write(S/'config/femto_depth_v4_target_centered_v33.json',cfg)
(S/'rgbd_v4/basin_parked_config.py').write_text('from .basin_arrival_config import PROFILE as PARENT_PROFILE, SETTINGS\n'
    'REVISION="rgbd-v4-target-centered-dev-v33"\nPROFILE=dict(PARENT_PROFILE,revision=REVISION)\n')
policy=(S/'rgbd_v4/basin_arrival_policy.py').read_text().replace('BasinArrivalPolicy','BasinParkedArrivalPolicy').replace('v32','v33')
policy=policy.replace('from .basin_track import BasinTrack','from .basin_track import BasinTrack\nfrom .basin_mission_track import BasinMissionTrack')
policy=policy.replace("self.target=(BasinTrack if self.category=='sink'", "self.target=(BasinMissionTrack if self.category=='sink'")
needle="        if (live.get('valid') and gap.get('valid') and gap.get('associated_with_target') and\n            (self.basin_orientation_source is None or self.basin_staging_reached)):"
assert policy.count(needle)==1
face='''        if self.basin_orientation_source is not None and self.basin_staging_reached:
            center=self.target.center()
            error=wrap(math.atan2(center[1]-pose[1],center[0]-pose[0])-pose[2])
            if abs(error)>self.op['staging_yaw_rad']:
                if abs(self.current_applied[0])>.005:
                    self.status='v33_brake_before_parked_basin_facing';return np.zeros(2)
                command=np.array([0.,np.clip(1.5*error,-self.v4['center_angular_speed_rad_s'],self.v4['center_angular_speed_rad_s'])])
                if self._waiting_for_pivot_reference(command):return np.zeros(2)
                if not self._gate(pose,command):
                    self.status='v33_parked_basin_facing_brake';return np.zeros(2)
                self.status='v33_face_basin_at_parking_pose';return command
'''
policy=policy.replace(needle,face+needle)
old="self.arrival_result=basin_arrival(live,gap,self.v4,self.op['local_entry_reference_max_s'])"
assert policy.count(old)==1;policy=policy.replace(old,"self.arrival_result=basin_arrival(live,gap,self.v4,self.v4['transit_memory_s'])")
(S/'rgbd_v4/basin_parked_policy.py').write_text(policy)
for name in ('rgbd_v4/configuration.py','rgbd_v4/receiver.py','rgbd_v2/plane_navigation.py'):
    p=S/name;old="'rgbd-v4-target-centered-dev-v32')";assert old in p.read_text()
    p.write_text(p.read_text().replace(old,"'rgbd-v4-target-centered-dev-v32','rgbd-v4-target-centered-dev-v33')"))
for name,start,end in (
    ('rgbd_v4/operable_config.py',"    if nav['revision']=='rgbd-v4-target-centered-dev-v32':","    if nav['revision']=='rgbd-v4-target-centered-dev-v31':"),
    ('femto_dev/stage2_nav3d.py',"            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v32':","            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v31':"),
    ('scripts/run_femto_nav3d_native.py',"                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v32':","                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v31':")):
    p=S/name;text=p.read_text();block=text[text.index(start):text.index(end)]
    new=block.replace('v32','v33').replace('basin_arrival_config','basin_parked_config').replace('basin_arrival_policy','basin_parked_policy').replace('BasinArrivalPolicy','BasinParkedArrivalPolicy')
    p.write_text(text.replace(start,new+start))
write(OUT/'initialization.json',dict(parent=str(P.relative_to(ROOT)),candidate=str(C.relative_to(ROOT)),
    reason='Current causal-map probe reaches frontal parking position with target outside view; finish facing before final servo. Current identity supports same-mission geometry independently of the old24s entry limit.',
    new_numeric_configuration_parameters=0,navigation_runs=0,board_control_unchanged=True,
    v31_and_v32_never_run=True,old_trials_preserved=True))
print(C)
