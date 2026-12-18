"""Preserve prior artifacts and append implementation-only documentation."""
import hashlib,json
from pathlib import Path
O=Path(__file__).resolve().parent
R=O.parents[2]
C=R/'depth_method/candidates/rgbd-v4-target-centered-v37'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text())
protected=read(O/'protected_before.json')
assert all(sha(R/n)==v for n,v in protected.items())
source=read(C/'source_sha256.json')
assert len(source)==564 and all(sha(C/'source'/n)==v for n,v in source.items())
g=read(O/'engineering_04/engineering_gate.json')
assert g['total']==2665 and g['applicable_total']==2661
assert g['synchronous_checks_passed'] and not g['blocking_failures'] and not g['skipped']
assert g['release_manifest_sha256']==sha(C/'release.json') and g['source_sha256']==source
validations=['implementation_validation.json','native_interface_validation.json','archived_observation_validation.json',
 'integration_validation.json','browser_validation.json','report_content_receipt.json']
assert all(read(O/n)['passed'] for n in validations)
assert read(O/'browser_validation.json')['html_sha256']==sha(O/'index.html')
assert read(O/'report_content_receipt.json')['html_sha256']==sha(O/'index.html')
assert read(O/'completion_status.json')['status']=='offline_checks_complete'
# Every failed attempt remains available, including the metadata-only mismatch.
assert all((O/n).exists() for n in ['engineering_01/engineering_tests.xml','engineering_02/engineering_tests.xml',
 'engineering_03/engineering_tests.xml','engineering_02_metadata_note.json','legacy_route_diagnostic.json',
 'archived_observation_01.log','archived_observation_02.log','archived_observation_03.log'])
text=f'''

<!-- depth-v37-architecture-cleanup-20261118:begin -->
## v37 架构精简与统一目标（2026-11-18，仅实现与离线验收）

- 用户在v36架构审查后要求“开始优化”。新增独立候选 `depth_method/candidates/rgbd-v4-target-centered-v37/`，564份来源；默认v17、冻结v36、历史实验及最新导航登记保持。[实现与核验HTML](depth_method/outputs/v4_architecture_cleanup_20261118_v37/index.html)。本轮新导航0、模型调用0，累计仍97次导航／22100次导航SAM。
- 盆体与普通目标使用同一图锚定停车记录，供规划、机身脱困与终点续接解析；已有停车目标时要求脱困终点存在后续路线。补齐盆体阶段二待恢复分支，实际应用计费和原预算保持。观察先建立有效参考再完成阶段；完整前壁跨度使用 `front_extent`，不足时显式冻结原完整掩码深度点 `stopped_mask_depth`，缺失来源不提交。当前身份和原参考时间分别记录，后续观测不移动已提交参考。
- 当前控制入口分公共核心和盆体行为；8份历史盆体策略及原测试逐字保留，当前profile展开保存，不再串联32份配置覆盖。盆体跟踪继承9层降为5层；完整同帧测量2次降为1次、投影3次降为1次；后端通过工厂一次创建。10个原运动方法和原符号运动认证AST一致，数值配置、地图／融合／原机身和全部提前制动保持，无新增数值调参项。基础历史继承仍有保留，不宣称全部历史模块移除。
- 完整工程全部2665项执行，最终原始通过{g['passed']}/2665，同步导航适用2661/2661通过；4项旧独立进程检查仍执行并单列，无跳过、改断言或放宽阈值。新增22项通过。工程01迁移错误、观测回放旧姿态覆盖错误均保留并修正；工程02通过但随后描述元数据变更，不能用于最终准入；工程03旧V2路径规划断言失败，原实现与v36逐字一致，三次原测试诊断通过，原失败无路线原因故根因未确认。该检查未豁免，工程04再次完整执行，与最终来源及登记严格匹配。最终全套通过仅是该冻结工程回归结果，不代表实时或硬件通过。
- 原v36停稳768/773来源对重建参考最大差异2.78e-17米，28个实际当前深度续跟帧的匹配点数逐一一致；另6帧旧RGB-D通过当前完整native接口，阶段与目标切换为注入，均不是新导航。原1277帧日志无损往返，序列化体积减19.4%。执行包格式保持；归档采用 `navigation_diagnostics_shared_fields_v1`，读取需 `rgbd_v4.navigation_diagnostics.read_decisions` 或CLI导出旧格式，不承诺旧工具直接读取紧凑JSONL。
- 原case12／RTX／Sim6.2 PhysX离线prepare与15项准入、26层USD组成检查通过，未启动Sim、相机、模型或执行器；场景与金属材质来源保持。HTML内嵌原v36完整960×360／5fps视频并明确标注旧结果，桌面／手机离线全片及尾段跳转通过。v37新连续闭环、停靠实测和速度改善仍未验收；下次真实运行须新输出重新prepare。未更新最新导航登记或恢复旧NFS，未停止其他任务。
- 凭证见同输出 `engineering_04/engineering_gate.json`、`implementation_validation.json`、`archived_observation_validation.json`、`legacy_route_diagnostic.json`、`integration_validation.json`、`browser_validation.json` 及 `delivery_receipt.json`。仅在全部离线验收后追加本节，旧AGENTS逐字保留。
<!-- depth-v37-architecture-cleanup-20261118:end -->
'''
a=R/'AGENTS.md'
before=a.read_bytes()
assert b'depth-v37-architecture-cleanup-20261118:begin' not in before
(O/'AGENTS.before.md').write_bytes(before)
a.write_bytes(before+text.encode())
assert a.read_bytes()[:len(before)]==before
assert all(sha(R/n)==v for n,v in protected.items() if n!='AGENTS.md')
receipt=dict(passed=True,candidate='rgbd-v4-target-centered-dev-v37',source_files=len(source),
 source_manifest_sha256=sha(C/'source_sha256.json'),release_manifest_sha256=sha(C/'release.json'),
 html_sha256=sha(O/'index.html'),engineering_gate_sha256=sha(O/'engineering_04/engineering_gate.json'),
 original_engineering_passed=g['passed'],original_engineering_total=g['total'],
 applicable_passed=g['applicable_passed'],applicable_total=g['applicable_total'],
 all_tests_executed=g['all_tests_executed'],skipped=g['skipped'],navigation_runs=0,model_calls=0,
 counters_unchanged=True,latest_evaluation_unchanged=True,default_unchanged=True,parent_candidate_unchanged=True,
 protected_files=len(protected),authorized_documentation_append_only=True,
 agents_before_sha256=hashlib.sha256(before).hexdigest(),agents_after_sha256=sha(a),
 receipts_sha256={n:sha(O/n) for n in validations},
 limitations=['No v37 closed-loop execution','No real-time or hardware acceptance',
 'Original legacy planner failure root cause not established; original failed run retained'])
(O/'delivery_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(receipt,ensure_ascii=False))
