"""Extract shared work-area control, excluding the retired view-repair chain."""
import ast
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
SRC=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v21/source/depth_method/rgbd_v4'
source=(SRC/'operable.py').read_text()
tree=ast.parse(source)
cls=next(n for n in tree.body if isinstance(n,ast.ClassDef))
methods={n.name:ast.get_source_segment(source,n) for n in cls.body if isinstance(n,ast.FunctionDef)}

header='''"""Current work-area routing and entry control, without legacy view bridges.

Historical OperablePolicy remains available for the original version tests.
The v21 policy inherits this core directly; its observation/recovery lifecycle
is owned by UnifiedWorkareaPolicy, rather than the v18/v19/v20 override chain.
"""
import math
import numpy as np
from rgbdnav.planning import wrap
from rgbd_v3.trajectory import DockPlan,transit_command,path_clear
from rgbd_v3.transit_clearance import margin,path_deviation
from rgbd_v3.transit_following import speed_cap
from rgbd_v3.return_trace import TravelHistory
from .policy import TargetCenteredPolicy
from .operable_config import validate_operable
from .dual_map import DualRayMap
from .fusion import FusedPivotSLAM
from .approach import measured_gap,straight_entry
from .visual_control import ObservedTracePlan
from .staging_plan import resolve as resolve_staging


class WorkareaControl(TargetCenteredPolicy):
'''
pieces=[]
for name in ['set_goal','_planning_circle','_transit_stop_replan','_select_dock',
             '_select_endpoint_dock','_next_goal_observation','_travel','_align']:
    text=methods[name]
    if name=='_select_dock':
        text=text.replace("        if self.op.get('preserve_pending_view_goal') and self.view_correction is not None:\n            return self._plan_pending_view(frame,pose)\n",'')
    if name=='_travel':
        text=text.replace("        if self.completed_view_bridge is not None and not self.completed_view_bridge.in_scope(frame.time_s,pose,self.target.fix):\n            self._release_completed_view_bridge('bounded_reference_expired',frame.time_s)\n",'')
        text=text.replace("        recovery=self._reobserve(frame,pose,stopped) if self.reobserve is not None or self.recovery.pending is not None else None\n        if recovery is not None:return recovery\n",'')
    # ast.get_source_segment retains body indentation but not the first line's.
    pieces.append('    '+text+'\n')
(SRC/'workarea_control.py').write_text(header+'\n'.join(pieces))
