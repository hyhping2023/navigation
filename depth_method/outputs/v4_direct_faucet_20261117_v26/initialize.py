"""Independent candidate: the faucet is the sink task's direct visual target."""
import hashlib
import json
import shutil
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
PARENT = ROOT / 'depth_method/candidates/rgbd-v4-target-centered-v25'
CANDIDATE = PARENT.with_name('rgbd-v4-target-centered-v26')
RUN = ROOT / 'classroom_scene/evaluations/kitchen20_sim62_transfer12_v25_20261117_v1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


protected = json.loads((RUN / 'protected_before.json').read_text())
protected = {name: sha(ROOT / name) for name in protected}
for base in (PARENT, RUN):
    for path in base.rglob('*'):
        if path.is_file() and not path.is_symlink() and '__pycache__' not in path.parts:
            protected[str(path.relative_to(ROOT))] = sha(path)
protected['AGENTS.md'] = sha(ROOT / 'AGENTS.md')
write(OUT / 'protected_before.json', protected)
(OUT / 'AGENTS_before.md').write_bytes((ROOT / 'AGENTS.md').read_bytes())
shutil.copytree(PARENT, CANDIDATE, symlinks=True)
for name in ('run.py', 'run_sim62.py'):
    path = CANDIDATE / name
    text = path.read_text().replace('v25', 'v26')
    text = text.replace("with_name('rgbd-v4-target-centered-v24')", "with_name('rgbd-v4-target-centered-v25')")
    path.write_text(text)

source = CANDIDATE / 'source/depth_method'
config = json.loads((source / 'config/femto_depth_v4_target_centered_v25.json').read_text())
config['revision'] = config['v4']['revision'] = 'rgbd-v4-target-centered-dev-v26'
config['semantic_experiment']['target_prompts']['sink'] = ['faucet']
config['semantic_experiment'].pop('sink_parts')
write(source / 'config/femto_depth_v4_target_centered_v26.json', config)
(source / 'rgbd_v4/direct_faucet_config.py').write_text(
    'from .faucet_entry_config import PROFILE as PARENT_PROFILE, SETTINGS\n'
    'REVISION="rgbd-v4-target-centered-dev-v26"\n'
    'PROFILE=dict(PARENT_PROFILE,revision=REVISION)\n')

# The board path is unchanged. Use its actual WorkareaViewTrack and RoutePolicy
# logic; the sink front comes from nearby measured depth without body semantics.
policy = (source / 'rgbd_v4/route_policy.py').read_text()
policy = policy.replace('RoutePolicy', 'DirectFaucetPolicy').replace('v23', 'v26')
policy = policy.replace('from .surface_edge import StoppedEdge',
                        'from .surface_edge import StoppedEdge, SurfaceEdgeReference')
policy = policy.replace('    def _new_edge_reference(self):\n',
    "    def _new_edge_reference(self):\n"
    "        if self.category=='sink':\n"
    "            return SurfaceEdgeReference(self.config,self.adapter,self.odometry)\n")
policy = policy.replace('One geometry owner, one recovery lifecycle and one native motion gate.',
    'Direct faucet target using the existing board localization and observation logic.')
(source / 'rgbd_v4/direct_faucet_policy.py').write_text(policy)

for name in ('rgbd_v4/configuration.py', 'rgbd_v4/receiver.py', 'rgbd_v2/plane_navigation.py'):
    path = source / name
    old = "'rgbd-v4-target-centered-dev-v25')"
    assert old in path.read_text(), name
    path.write_text(path.read_text().replace(old,
        "'rgbd-v4-target-centered-dev-v25','rgbd-v4-target-centered-dev-v26')"))
for name, start, end in (
    ('rgbd_v4/operable_config.py',
     "    if nav['revision']=='rgbd-v4-target-centered-dev-v25':",
     "    if nav['revision']=='rgbd-v4-target-centered-dev-v24':"),
    ('femto_dev/stage2_nav3d.py',
     "            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v25':",
     "            if key=='reverse_allowed' and settings.get('revision')=='rgbd-v4-target-centered-dev-v24':"),
    ('scripts/run_femto_nav3d_native.py',
     "                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v25':",
     "                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v24':")):
    path = source / name
    text = path.read_text()
    block = text[text.index(start):text.index(end)]
    new = block.replace('v25', 'v26').replace('faucet_entry_config', 'direct_faucet_config')
    new = new.replace('faucet_entry_policy', 'direct_faucet_policy').replace('FaucetEntryPolicy', 'DirectFaucetPolicy')
    path.write_text(text.replace(start, new + start))

(CANDIDATE / 'README.md').write_text('''# v26 水龙头直接定位

按用户新授权，洗手架任务直接检测 `faucet`，使用与案板相同的
`WorkareaViewTrack`：图像横向中心与同帧深度、裁切仅作方向线索、
两次独立停稳观测、同实例关联、停稳窗口内一次提交。

取消完整盆体／架子首帧配对、部件相对高度、盆体偏移标定、
当前盆体掩码与完整盆体点云的关联要求。水龙头不再需要 v24/v25
的独立 landmark 通道，也不再使用水龙头中位高度的 4 厘米关联门。

进场前缘由水龙头附近的当前真实深度拟合，不要求盆体或架子的语义掩码。
沿用原前缘拟合、停稳确认与时效；该几何关联没有盆体身份保证，
邻近台面混淆须在后续闭环中核验。停车距离按车身与实测前缘计算，
不会直接撞向水龙头坐标。

原地图、定位、整机与全部制动认证、速度、余量、恢复预算和旧评分保留。
默认仍 v17，v25 来源与失败报告保持。显式入口 `run.py`、`run_sim62.py`。
本轮仅实现与离线验证，不将旧轨迹回放作为新闭环成绩。
''')
write(OUT / 'initialization.json', dict(candidate=str(CANDIDATE.relative_to(ROOT)),
    parent=str(PARENT.relative_to(ROOT)), protected_files=len(protected),
    navigation_runs=0, model_calls=0))
print(json.dumps(dict(candidate=str(CANDIDATE), protected_files=len(protected))))
