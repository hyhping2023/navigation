"""Repair the observed moving-detection / stopped-bootstrap scheduling conflict."""
import hashlib
import json
import shutil
from pathlib import Path

OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
P=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v29'
C=P.with_name('rgbd-v4-target-centered-v30')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
if not C.exists():
    write(OUT/'protected_before.json',{str(p.relative_to(ROOT)):sha(p) for p in P.rglob('*') if p.is_file()})
    shutil.copytree(P,C,symlinks=True)
    for name in ('run.py','run_sim62.py','check.py'):
        p=C/name
        p.write_text(p.read_text().replace('v29','v30').replace("with_name('rgbd-v4-target-centered-v27')","with_name('rgbd-v4-target-centered-v29')"))
else:
    # Resume only the interrupted, never registered partial copy from attempt 1.
    assert not (OUT/'initialization.json').exists()
    assert all(sha(C/'source'/n)==h for n,h in json.loads((P/'source_sha256.json').read_text()).items())
    write(OUT/'initialization_attempt_01.json',dict(passed=False,phase='pre_registration_copy',
        reason='Shared snippet occurs in front and basin branches; restrict edit to basin branch',
        navigation_runs=0,registered_source_changed=False))
S=C/'source/depth_method'
cfg=json.loads((S/'config/femto_depth_v4_target_centered_v29.json').read_text())
cfg['revision']=cfg['implementation_revision']=cfg['v4']['revision']='rgbd-v4-target-centered-dev-v30'
write(S/'config/femto_depth_v4_target_centered_v30.json',cfg)
(S/'rgbd_v4/basin_acquisition_config.py').write_text(
    'from .basin_config import PROFILE as PARENT_PROFILE, SETTINGS\n'
    'REVISION="rgbd-v4-target-centered-dev-v30"\n'
    'PROFILE=dict(PARENT_PROFILE,revision=REVISION)\n')
policy=(S/'rgbd_v4/basin_policy.py').read_text().replace('BasinPolicy','BasinAcquisitionPolicy').replace('v29','v30')
policy=policy.replace('"""Direct faucet target using the existing board localization and observation logic."""',
    '"""Front-free basin approach; stop for first metric acquisition before resuming transit."""')
needle="        if self.transfer_required:\n            command=self._transfer_travel(frame,pose,stopped)"
assert policy.count(needle)==2
before,after=policy.rsplit(needle,1)
policy=before+(
    "        if self.target.fix is None:\n"
    "            live=self.target.live(pose,frame.time_s)\n"
    "            if (live.get('valid') and live.get('current_complete') and\n"
    "                0<=live.get('source_age_s',math.inf)<=self.target.p['local_source_age_s']):\n"
    "                # Keep the existing stopped-pair requirement; give it time to run.\n"
    "                # An obsolete bearing-exploration route must not bypass observation selection.\n"
    "                self.transit_path=None;self.transit_role=None;self.route_tracking=None\n"
    "                self._signed_path=None;self._reverse_route=False;self.transit_brake_pending=True\n"
    "                self.status='v30_stop_for_first_metric_basin_pair';return np.zeros(2)\n"
    +needle)+after
(S/'rgbd_v4/basin_acquisition_policy.py').write_text(policy)
for name in ('rgbd_v4/configuration.py','rgbd_v4/receiver.py','rgbd_v2/plane_navigation.py'):
    p=S/name;old="'rgbd-v4-target-centered-dev-v29')";assert old in p.read_text()
    p.write_text(p.read_text().replace(old,"'rgbd-v4-target-centered-dev-v29','rgbd-v4-target-centered-dev-v30')"))
for name,start,end in (
    ('rgbd_v4/operable_config.py',"    if nav['revision']=='rgbd-v4-target-centered-dev-v29':","    if nav['revision']=='rgbd-v4-target-centered-dev-v27':"),
    ('femto_dev/stage2_nav3d.py',"            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v29':","            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v27':"),
    ('scripts/run_femto_nav3d_native.py',"                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v29':","                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v27':")):
    p=S/name;text=p.read_text();block=text[text.index(start):text.index(end)]
    new=block.replace('v29','v30').replace('basin_config','basin_acquisition_config').replace('basin_policy','basin_acquisition_policy').replace('BasinPolicy','BasinAcquisitionPolicy')
    p.write_text(text.replace(start,new+start))
write(OUT/'initialization.json',dict(parent=str(P.relative_to(ROOT)),candidate=str(C.relative_to(ROOT)),
    reason='Actual v29 complete metric detections repeatedly deferred while one-frame exploration stops resume motion',
    parameter_changes=0,navigation_runs=0,old_candidate_modified=False))
print(C)
