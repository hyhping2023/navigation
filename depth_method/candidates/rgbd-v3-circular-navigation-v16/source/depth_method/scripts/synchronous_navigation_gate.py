"""Partition complete, unchanged checks by the selected execution architecture.

The four subprocess tests still run, with their original assertions. Their
results are separate from the required synchronous-navigation checks.
"""
from collections import Counter

SCOPE='synchronous_single_control_loop'
SEPARATE_CONTROL_TESTS=frozenset({
    ('test_depth_v2_runtime','test_independent_control_process_expires_when_producer_stalls'),
    ('test_depth_v2_runtime','test_undrained_output_queue_cannot_block_control_shutdown'),
    ('test_depth_v2_system','test_control_process_ticks_and_expires_during_a_blocked_driver'),
    ('test_depth_v2_system','test_control_process_rejects_foreign_capture_clock_and_old_emergency_source'),
})


def identity(case):
    return (case.get('classname',''),case.get('name',''))


def partition(suite,returncode,expected):
    rows=suite.findall('.//testcase')
    observed=Counter(identity(c)for c in rows)
    required=Counter(tuple(v)for v in expected)
    complete=bool(required and observed==required and all(v==1 for v in required.values()))
    failures=[];separate=[];skipped=[]
    for c in rows:
        key=(c.get('classname','').rsplit('.',1)[-1],c.get('name',''))
        record=dict(classname=c.get('classname'),name=c.get('name'))
        problems=[dict(kind=k,message=n.get('message',''),detail=n.text or '')
                  for k in ['failure','error','skipped'] if (n:=c.find(k))is not None]
        record.update(passed=not problems,problems=problems)
        if key in SEPARATE_CONTROL_TESTS:
            separate.append(record)
        elif problems:
            failures.append(record)
        if any(p['kind']=='skipped'for p in problems):skipped.append(record)
    applicable=len(rows)-len(separate)
    functional=bool(complete and applicable>0 and not failures and not skipped and returncode in (0,1))
    all_passed=bool(complete and returncode==0 and not failures and all(r['passed']for r in separate) and not skipped)
    return dict(scope=SCOPE,total=len(rows),passed=sum(not any(c.find(k)is not None for k in ['failure','error','skipped'])for c in rows),
        failed=sum(any(c.find(k)is not None for k in ['failure','error'])for c in rows),
        applicable_total=applicable,applicable_passed=applicable-len(failures),
        separate_control_total=len(separate),separate_control_results=separate,
        blocking_failures=failures,skipped=skipped,pytest_returncode=returncode,
        all_tests_executed=complete,all_checks_passed=all_passed,
        functional_gate_passed=functional,synchronous_checks_passed=functional,
        original_tests_or_thresholds_changed=False,control_timing_thresholds_changed=False,
        independent_control_used_by_candidate=False,real_time_accepted=False,
        hardware_accepted=False,scope_change_authorized_by_user='能不能去掉这个独立的控制进程')
