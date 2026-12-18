"""Create an isolated experiment; preserve the complete previous experiment."""
import hashlib
import json
import shutil
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
PARENT = ROOT / 'depth_method/candidates/rgbd-v4-target-centered-v26'
CANDIDATE = PARENT.with_name('rgbd-v4-target-centered-v27')
PRIOR = ROOT / 'classroom_scene/evaluations/kitchen20_sim62_transfer12_v26_20261117_v1'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
def write(p, data): p.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')

assert not CANDIDATE.exists()
protected = json.loads((PRIOR/'protected_before.json').read_text())
protected = {name: sha(ROOT/name) for name in protected}
for base in (PARENT, PRIOR, ROOT/'depth_method/outputs/v4_direct_faucet_20261117_v26'):
    for p in base.rglob('*'):
        if p.is_file() and not p.is_symlink() and '__pycache__' not in p.parts:
            protected[str(p.relative_to(ROOT))] = sha(p)
write(OUT/'protected_before.json', protected)
(OUT/'AGENTS_before.md').write_bytes((ROOT/'AGENTS.md').read_bytes())
shutil.copytree(PARENT, CANDIDATE, symlinks=True)
for name in ('run.py', 'run_sim62.py', 'check.py'):
    p = CANDIDATE/name
    p.write_text(p.read_text().replace('v26', 'v27').replace(
        "with_name('rgbd-v4-target-centered-v25')", "with_name('rgbd-v4-target-centered-v26')"))
source = CANDIDATE/'source/depth_method'
config = json.loads((source/'config/femto_depth_v4_target_centered_v26.json').read_text())
config['revision'] = config['v4']['revision'] = 'rgbd-v4-target-centered-dev-v27'
config['operable']['transfer_observation_radius_m'] = 1.5
write(source/'config/femto_depth_v4_target_centered_v27.json', config)
(source/'rgbd_v4/transfer_observation_config.py').write_text(
    'from .direct_faucet_config import PROFILE as PARENT_PROFILE, SETTINGS as PARENT_SETTINGS\n'
    'REVISION="rgbd-v4-target-centered-dev-v27"\n'
    'PROFILE=dict(PARENT_PROFILE,revision=REVISION)\n'
    'SETTINGS=dict(PARENT_SETTINGS,transfer_observation_radius_m=1.5)\n')
policy = (source/'rgbd_v4/direct_faucet_policy.py').read_text()
policy = policy.replace('DirectFaucetPolicy', 'TransferObservationPolicy').replace('v26', 'v27')
policy = policy.replace('import math\n', 'import math\nimport copy\n')
policy = policy.replace('from .target import ', 'from .target import ')
policy = policy.replace('from .staging_plan import release,resolve',
    'from .staging_plan import release,resolve\nfrom .target import base_points, world_points')
policy = policy.replace('        self.handover_scan=None\n', '        self.handover_scan=None\n')
anchor = '        self.__dict__.pop(\'observation_moves\',None)\n'
assert anchor in policy
policy = policy.replace(anchor, anchor + '''        self.transfer_required=self.leg>0
        self.transfer_state='locate' if self.transfer_required else 'not_required'
        self.transfer_source=None;self.transfer_destination=None
        self.transfer_observe_since=None;self.transfer_started_s=None
        self.transfer_events=[];self.transfer_candidates=[]
''')
needle = '        if self.target.geometry_revision!=self._geometry_seen:\n'
policy = policy.replace(needle, '''        if self.transfer_required:
            self._geometry_seen=self.target.geometry_revision
            self._update_transfer_observation(frame,pose,stopped)
            self.edge_diagnostic=self.edge.diagnostics(pose,frame.time_s)
            self.edge_diagnostic['map_reference_valid']=self._mapped_edge_ready()
            self.edge_diagnostic['geometry_version']=self.geometry_version
            return
''' + needle)
needle = '        self.target.view_refresh_allowed_since_s=since if stopped and self.stage==2 else None\n'
policy = policy.replace(needle, '''        if self.transfer_required and self.transfer_state in ('observe','front'):
            since=self.transfer_observe_since
''' + needle)
needle = '        if self.target.fix is None:\n            command=self._observe_current_view(frame,pose,stopped)\n'
assert needle in policy
policy = policy.replace(needle, '''        if self.transfer_required:
            command=self._transfer_travel(frame,pose,stopped)
            if command is not None:return command
''' + needle)
needle = '        packet[\'v4\'].update(task_region='
assert needle in policy
policy = policy.replace(needle, "        packet['v4'].update(transfer_observation=self._transfer_diagnostic(frame),task_region=")
(source/'rgbd_v4/transfer_observation_policy.py').write_text(policy)
for name in ('rgbd_v4/configuration.py', 'rgbd_v4/receiver.py', 'rgbd_v2/plane_navigation.py'):
    p=source/name
    old="'rgbd-v4-target-centered-dev-v26')"
    assert old in p.read_text(), name
    p.write_text(p.read_text().replace(old,"'rgbd-v4-target-centered-dev-v26','rgbd-v4-target-centered-dev-v27')"))
for name,start,end in (
    ('rgbd_v4/operable_config.py',"    if nav['revision']=='rgbd-v4-target-centered-dev-v26':", "    if nav['revision']=='rgbd-v4-target-centered-dev-v25':"),
    ('femto_dev/stage2_nav3d.py',"            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v26':", "            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v25':"),
    ('scripts/run_femto_nav3d_native.py',"                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v26':", "                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v25':")):
    p=source/name; text=p.read_text(); block=text[text.index(start):text.index(end)]
    new=block.replace('v26','v27').replace('direct_faucet_config','transfer_observation_config')
    new=new.replace('direct_faucet_policy','transfer_observation_policy').replace('DirectFaucetPolicy','TransferObservationPolicy')
    p.write_text(text.replace(start,new+start))
write(OUT/'initialization.json',dict(parent=str(PARENT.relative_to(ROOT)),
    candidate=str(CANDIDATE.relative_to(ROOT)),protected_files=len(protected),navigation_runs=0,model_calls=0))
print(json.dumps(dict(candidate=str(CANDIDATE),protected_files=len(protected))))
