# rgbd-v3-circular-navigation-dev-v30

Independent development candidate from frozen v29; official depth rgbd-v2final and radar v8final remain unchanged.

- Screen native SE2 proposals over the complete accepted-reference interval using execution feedback; feedback never supplies a pose. Anomalous/reacquired candidates require measured bidirectional multi-density depth corroboration before commit. Unconfirmed candidates enter existing bounded stopped recovery.
- Bind nonzero motion to the applied graph and recovered-pose revisions. Current-pose recovery does not translate historical depth observations; validated graph changes continue through source-anchored incremental tiles.
- After three repeated route refusals or 0.5 seconds, stop and select an alternate observation/entry route, with original view and recovery budgets. Preserve locked target identities and zero-progress timer.
- Prefer an earlier executed return pose with a measured 0.25 m departure prefix. Prefixes affect ranking only; the next real command still needs its original complete lease and early brakes.
- Scale near-boundary connector speed to control sampling cover; preserve circle/body/unknown/occupancy/clearance-gain checks.
- Use a private writable native runtime temporary directory for the exact ray raster compiler.

422 frozen runtime sources, 23 new regressions. Relevant tests: 109/109. Complete engineering execution: 1993/1993, synchronous applicable 1989/1989. Full gate is newly executed, not reused.

Same original RGB-D frames 825–828 reproduce v29 motion rejection and the following 7.16 cm jump. v30 independently corroborates an 8.27 mm depth motion at frame826 and tracks subsequent archived frames. This is component replay, not a simulated future trajectory or navigation success.

One original case12 board→sink native run is registered in `classroom_scene/evaluations/kitchen20_v3_rewrite_20261112_v30/`; its actual outcome and complete embedded report are published after completion. Two-goal budget240 seconds; original scores and all previous failures retained. No automatic retry. Real-time and hardware unaccepted.

实际执行勘误：计划240秒，但继承入口版本白名单遗漏v30，实际120秒。原始结果保留，未完成连续转移；不得作为240秒验证。见报告budget_condition_mismatch.json。
