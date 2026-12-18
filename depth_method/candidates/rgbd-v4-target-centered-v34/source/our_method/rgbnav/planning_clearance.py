"""Reserve a tracking/scan-update tube without reducing execution clearance."""
from .clearance_recovery import RecoveryChecker


class PlanningChecker(RecoveryChecker):
    def __init__(self, grid):
        super().__init__(grid)
        self.margin += max(0., float(grid.config.get('practical_motion', {}).get('planning_extra_margin_m', 0.)))
