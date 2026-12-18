"""One explicit stage-two speed ceiling shared by planning and execution."""
import math


def stage2_linear_limit(settings, execution=None):
    value = settings.get('stage2_linear_speed_limit_m_s', .12)
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or
            not math.isfinite(value) or not 0 < value <= .15):
        raise ValueError('Stage-two speed must fit the existing 0.15 m/s actuator contract')
    if execution is not None and value > execution['linear_speed_m_s']:
        raise ValueError('Stage-two speed exceeds the configured actuator limit')
    return float(value)
