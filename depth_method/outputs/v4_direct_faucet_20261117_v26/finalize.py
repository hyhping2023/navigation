"""Publish implementation evidence and prepend an explicit workspace note."""
import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
CANDIDATE = ROOT / 'depth_method/candidates/rgbd-v4-target-centered-v26'
read = lambda p: json.loads(p.read_text())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


evidence = ['implementation_validation.json', 'observation_replay.json', 'integration_validation.json',
    'engineering_01/engineering_gate.json', 'prepared_case12/scene_adaptation.json',
    'report_media.json', 'browser_validation.json', 'audit_tooling_attempts.json']
assert all(read(OUT / name)['passed'] for name in evidence)
protected = read(OUT / 'protected_before.json')
assert all(sha(ROOT / name) == digest for name, digest in protected.items())
hashes = read(CANDIDATE / 'source_sha256.json')
assert all(sha(CANDIDATE / 'source' / name) == digest for name, digest in hashes.items())
assert read(ROOT / 'classroom_scene/current_evaluation.json') == read(OUT / 'prepared_case12/registration_before.json')
old_notes = (OUT / 'AGENTS_before.md').read_bytes()
assert (ROOT / 'AGENTS.md').read_bytes() == old_notes
note = '''<!-- depth-v26-direct-faucet-20261117:begin -->
## v26 水龙头直接定位（2026-11-17，用户取消盆体与架子限制）

- 用户明确取消先前盆体／架子限制，要求水龙头回归案板定位逻辑。新增独立候选 `depth_method/candidates/rgbd-v4-target-centered-v26/`，521 份来源；默认仍 v17，旧候选及全部失败报告保持。[实现与离线验证 HTML](depth_method/outputs/v4_direct_faucet_20261117_v26/index.html)。本轮导航 0／模型 0，累计仍 **87／20190**。
- sink 任务的主目标提示改为 `faucet`，通过普通检测字段直接进入案板同类 `WorkareaViewTrack`：同帧掩码中心射线＋深度、四边裁切仅方向、原两次停稳一致确认、原 40 cm 同实例关联、每个停稳窗口一次提交。取消完整盆体／架子首次配对、盆体偏移标定、水龙头中位高度 4 cm 关联门、当前盆体掩码和完整盆体点云要求；不再依赖 v24/v25 独立 landmark 通道。
- 水龙头定位与实测前缘分开：sink 前缘用现有 `SurfaceEdgeReference` 从附近当前深度拟合，不要求盆体／架子语义；原停稳前缘对及 2 秒时效保持。案板／冰箱仍为原 `AssociatedSurfaceEdge`。取消语义依赖不删除真实障碍；原地图、深度量程、定位融合、整机 4 cm 余量、全部提前制动、速度、三次恢复预算和旧评分保持，无新增数值调参项。仅移除 V4 未实例化但加载时仍强制配对的旧 `depth_v2.staged_approach` 配置；V4 观察位规划不变。
- 完整工程 **2541／2541**（原2523＋新增18），原测试逐字保持，无过滤／跳过／豁免；匹配回执 `depth_method/outputs/v4_direct_faucet_20261117_v26/engineering_01/engineering_gate.json`。16 个原定位／观测／地图／运动核心文件保持；新控制器直接继承 `WorkareaControl`，与现有案板／v23 控制方法按修订号归一后仅前缘工厂不同，未叠加水龙头特殊控制链。
- 原 v25 的282次同帧观测经实际 `TargetCenteredPolicy` 入口回放，洗手架140次，只将原独立水龙头掩码放入普通目标字段，不提供盆体。77.9／78.4秒两次原停稳源建立直接水龙头目标，原停稳窗口共提交4次。原17次高度拒绝中14次深度／实例测量可用，另外3次因真实裁切继续拒绝；不是17次提交或新导航。848份回放输入指纹核验，原后续图像不作为新动作结果。
- 显式 `run.py --mode verify/prepare`、`run_sim62.py` 已接通，14项兼容准入通过；`prepared_case12/` 仅准备原 case12、RTX／Sim 6.2 PhysX、原 WFOV及240秒预算，USD离线组成26层／923prim／缺失0。未启动仿真、模型服务或执行器；下次正式运行须新输出重新prepare绑定最新登记及521份来源／2541项完整门。
- 38457项既有保护文件保持；最后仅按本次实现更新根 `AGENTS.md`，原内容逐字保留并单列回执，最新评测登记未改。独立HTML直接内嵌原v25完整960×360／5fps失败视频（明确非v26）、原RGB加SVG范围／中心线；桌面／手机离线完整播放、尾段跳转通过。首次遗留配置依赖、两项新夹具设置及回放工具过度期待17次全部可用的失败均保留，修正未放宽裁切或到达门。
- 限制：水龙头图像中心仍是随视角变化的代表点；附近几何前缘没有盆体身份保证，可能混入邻近台面。v26完整闭环、停靠位置／前缘精度、目标持续可见性、实时和硬件仍未验收。凭证见同输出 `implementation_validation.json`、`observation_replay.json`、`integration_validation.json`、`browser_validation.json` 与 `delivery_receipt.json`。
<!-- depth-v26-direct-faucet-20261117:end -->

'''
(ROOT / 'AGENTS.md').write_bytes(note.encode() + old_notes)
assert (ROOT / 'AGENTS.md').read_bytes().endswith(old_notes)
write(OUT / 'workspace_notes_update.json', dict(passed=True,
    scope='Prepend current authorized implementation record; old notes retained byte for byte.',
    old_sha256=hashlib.sha256(old_notes).hexdigest(), new_sha256=sha(ROOT / 'AGENTS.md'),
    prefix_bytes=len(note.encode()), original_bytes_preserved=True))
changed = [name for name, digest in protected.items() if sha(ROOT / name) != digest]
assert changed == ['AGENTS.md']
evidence += ['workspace_notes_update.json']
write(OUT / 'delivery_receipt.json', dict(passed=True,
    candidate='rgbd-v4-target-centered-dev-v26', source_files=len(hashes), engineering_checks=2541,
    source_manifest_sha256=sha(CANDIDATE / 'source_sha256.json'),
    release_manifest_sha256=sha(CANDIDATE / 'release.json'), report_html_sha256=sha(OUT / 'index.html'),
    navigation_runs=0, model_calls=0, cumulative_navigation_runs=87, cumulative_SAM_calls=20190,
    scope='Implementation and archived component validation only; no new closed-loop acceptance.',
    original_reports_and_scores_preserved=True, evaluation_registry_unchanged=True, default_release_unchanged=True,
    protected_files=len(protected), protected_files_unchanged=len(protected)-1,
    authorized_notes_only_change=changed, original_notes_bytes_preserved=True,
    evidence_sha256={name: sha(OUT / name) for name in evidence}))
print(json.dumps(dict(passed=True, source_files=len(hashes), engineering_checks=2541,
    protected_files=len(protected), new_navigation_runs=0, report=str(OUT / 'index.html'))))
