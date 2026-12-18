"""Independent optional 3D basin-normal parking-pose experiment; keep v30 frozen."""
import hashlib,json,shutil
from pathlib import Path
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
P=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v30';C=P.with_name('rgbd-v4-target-centered-v31')
D30=OUT.with_name('v4_basin_optimization_20261118_v30')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
assert not C.exists()
write(OUT/'protected_before.json',{str(p.relative_to(ROOT)):sha(p) for p in P.rglob('*') if p.is_file()})
shutil.copytree(P,C,symlinks=True)
for name in ('run.py','run_sim62.py','check.py'):
    p=C/name;p.write_text(p.read_text().replace('v30','v31').replace("with_name('rgbd-v4-target-centered-v29')","with_name('rgbd-v4-target-centered-v30')"))
S=C/'source/depth_method';cfg=json.loads((S/'config/femto_depth_v4_target_centered_v30.json').read_text())
cfg['revision']=cfg['implementation_revision']=cfg['v4']['revision']='rgbd-v4-target-centered-dev-v31'
write(S/'config/femto_depth_v4_target_centered_v31.json',cfg)
(S/'rgbd_v4/basin_pose_config.py').write_text('from .basin_acquisition_config import PROFILE as PARENT_PROFILE, SETTINGS\n'
    'REVISION="rgbd-v4-target-centered-dev-v31"\nPROFILE=dict(PARENT_PROFILE,revision=REVISION)\n')
shutil.copy2(D30/'research/plane_orientation.py',S/'rgbd_v4/basin_plane.py')
policy=(S/'rgbd_v4/basin_acquisition_policy.py').read_text().replace('BasinAcquisitionPolicy','BasinPosePolicy').replace('v30','v31')
policy=policy.replace('from .basin_track import BasinTrack','from .basin_track import BasinTrack\nfrom .basin_plane import fit_basin_orientation')
needle='        self.transfer_events=[];self.transfer_candidates=[]'
assert policy.count(needle)==1
policy=policy.replace(needle,needle+'\n        self.basin_orientation_source=None;self.basin_staging_reached=False')
needle="        self._transfer_event('near_basin_ready',frame,confirmation_sequences=list(a['confirmation_sequences']),"
assert policy.count(needle)==1
policy=policy.replace(needle,"        self._observe_basin_orientation(frame,pose)\n"+needle)
needle="    def _select_dock(self,frame,pose):\n        if self.category!='sink':return super()._select_dock(frame,pose)"
assert policy.count(needle)==1
new='''    def _observe_basin_orientation(self,frame,pose):
        source=self.target.surface_source
        self.basin_orientation_source=None;self.basin_staging_reached=False
        if source is None:return
        model=fit_basin_orientation(source['points'],self.op['edge_max_residual_m'],
            self.target.p['minimum_depth_points'])
        if model is None:return
        self.basin_orientation_source=dict(anchor=source['anchor'],pose=source['pose'].copy(),
            yaw=model['yaw'],sequence=source['sequence'],time_s=source['time_s'])
        self._transfer_event('basin_parking_orientation_observed',frame,
            source_sequence=source['sequence'],source_time_s=source['time_s'],
            points=model['points'],residual_m=model['residual_m'],normal_base=model['normal'].tolist(),
            guides_parking_pose_only=True,free_space_authority=False)

    def _basin_parking_heading(self):
        source=self.basin_orientation_source
        if source is None:return None
        pose=self.odometry.source_pose(source['anchor'],source['pose'])
        return wrap(pose[2]+source['yaw'])

'''+needle
policy=policy.replace(needle,new)
needle="        angle=math.atan2(pose[1]-center[1],pose[0]-center[0]);distance=np.linalg.norm(center[:2]-pose[:2])"
assert policy.count(needle)==1
policy=policy.replace(needle,"        heading=self._basin_parking_heading()\n        angle=(math.atan2(pose[1]-center[1],pose[0]-center[0]) if heading is None else wrap(heading+math.pi))\n        distance=np.linalg.norm(center[:2]-pose[:2])")
policy=policy.replace("                if radius>=distance-self.op['target_endpoint_tolerance_m']:continue", "                if heading is None and radius>=distance-self.op['target_endpoint_tolerance_m']:continue")
needle="        if live.get('valid') and gap.get('valid') and gap.get('associated_with_target'):"
assert policy.count(needle)==1
policy=policy.replace(needle,"        if (live.get('valid') and gap.get('valid') and gap.get('associated_with_target') and\n            (self.basin_orientation_source is None or self.basin_staging_reached)):")
needle="                self.transit_path=None;self.transit_role=None;self.route_tracking=None;self.basin_staging_source=None"
assert policy.count(needle)==1
policy=policy.replace(needle,needle+"\n                self.basin_staging_reached=True")
policy=policy.replace("self.basin_staging_source=None;self.local_wait_since=None", "self.basin_staging_source=None;self.basin_staging_reached=False;self.local_wait_since=None")
policy=policy.replace("self.route_tracking=None;self.basin_staging_source=None\n            self.status='v31_basin_back_to_stage2_clearance'", "self.route_tracking=None;self.basin_staging_source=None;self.basin_staging_reached=False\n            self.status='v31_basin_back_to_stage2_clearance'")
(S/'rgbd_v4/basin_pose_policy.py').write_text(policy)
for name in ('rgbd_v4/configuration.py','rgbd_v4/receiver.py','rgbd_v2/plane_navigation.py'):
    p=S/name;old="'rgbd-v4-target-centered-dev-v30')";assert old in p.read_text()
    p.write_text(p.read_text().replace(old,"'rgbd-v4-target-centered-dev-v30','rgbd-v4-target-centered-dev-v31')"))
for name,start,end in (
    ('rgbd_v4/operable_config.py',"    if nav['revision']=='rgbd-v4-target-centered-dev-v30':","    if nav['revision']=='rgbd-v4-target-centered-dev-v29':"),
    ('femto_dev/stage2_nav3d.py',"            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v30':","            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v29':"),
    ('scripts/run_femto_nav3d_native.py',"                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v30':","                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v29':")):
    p=S/name;text=p.read_text();block=text[text.index(start):text.index(end)]
    new=block.replace('v30','v31').replace('basin_acquisition_config','basin_pose_config').replace('basin_acquisition_policy','basin_pose_policy').replace('BasinAcquisitionPolicy','BasinPosePolicy')
    p.write_text(text.replace(start,new+start))
tests=(D30/'research/test_plane_orientation.py').read_text().replace('from plane_orientation import','from rgbd_v4.basin_plane import')
(C/'tests/test_v4_basin_plane.py').write_text(tests)
write(OUT/'initialization.json',dict(parent=str(P.relative_to(ROOT)),candidate=str(C.relative_to(ROOT)),
    reason='Use optional measured 3D basin-wall orientation to select a stage2 parking pose before final servo',
    policy_numeric_configuration_changes=0,navigation_runs=0,old_candidate_modified=False,
    active_v30_trial_unchanged=True,not_registered_or_run_yet=True))
print(C)
