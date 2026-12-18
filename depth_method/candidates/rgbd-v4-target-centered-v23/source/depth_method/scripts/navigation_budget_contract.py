"""Evaluation-only budget binding; no geometry or target input to policy."""
import math

CONTRACT = dict(single_goal_seconds=120., multi_goal_seconds=240., startup_seconds=45.)
LEGACY = frozenset('rgbd-v3-circular-navigation-dev-v'+str(n) for n in range(18,30))


def extended_budget_authorized(release):
    contract=release.get('navigation_budget_contract')
    if contract is not None:
        if (contract != CONTRACT or release.get('multi_goal_budget_user_authorized') is not True
                or not release.get('selected_version','').startswith(('rgbd-v3-circular-navigation-dev-v','rgbd-v4-target-centered-dev-v'))):
            raise ValueError('Invalid or unauthorized navigation budget contract')
        return True
    if release.get('selected_version') in LEGACY:
        return True  # Preserve previously frozen authorizations, not future versions.
    if release.get('multi_goal_budget_user_authorized') is True:
        raise ValueError('Authorized candidate is missing its explicit budget contract')
    return False


def navigation_budget(release,cases):
    extended=extended_budget_authorized(release)
    return {c['id']:240. if extended and c.get('warmup_required') else 120. for c in cases}


def verify_plan_budget(plan,experiment,cases,release):
    budgets=navigation_budget(release,cases)
    if (set(plan['cases']) != set(budgets) or set(experiment['cases']) != set(budgets)
            or plan['revision'] != release['selected_version'] or experiment['revision'] != plan['revision']
            or float(plan['native_seconds_limit']) != max(budgets.values())
            or float(experiment['native_seconds_limit']) != max(budgets.values())
            or float(plan['startup_seconds_limit']) != 45.
            or (extended_budget_authorized(release) and experiment.get('native_case_seconds_limits') != budgets)):
        raise ValueError('Plan/prepared/authorized budget mismatch; no models or motion started')
    return dict(passed=True,case_seconds=budgets,planned_seconds=plan['native_seconds_limit'],
                prepared_seconds=experiment['native_seconds_limit'],startup_seconds=45.,motion_started=False)


def session_end_time_code(current,duration_s,time_codes_per_second):
    # Time range follows an already admitted job, it is not authorization.
    values=[float(current),float(duration_s),float(time_codes_per_second)]
    if not all(math.isfinite(x) for x in values) or values[1]<=0 or values[2]<=0:
        raise ValueError('Invalid simulation timeline')
    return max(values[0],(values[1]+5.)*values[2])
