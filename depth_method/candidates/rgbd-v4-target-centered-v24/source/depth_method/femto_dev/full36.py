"""All-station close docking and source-to-target continuity for the 36 tasks."""
from .aligned_close import AlignedClosePolicy,load_aligned_close


def load_full36():
    c=load_aligned_close()
    # A desk-side start can be over six metres from the fridge. Expand the
    # storage bounds only; every added voxel starts unknown.
    c['mapping']['extent_m']=16.
    c['development']['station_standoff_from_measured_surface_m']={k:.12 for k in ['fridge','board','sink']}
    c['development']['close_approach']['profile']='full36_close_v3'
    c['development']['full36']={
        'original_start_and_goal_order_preserved':True,
        'continuous_leg_uses_original_fixed_prior_anchor':True,
        'new_clearance_prior_at_source':False,
        'next_leg_starts_in_stage2_after_confirmed_stopped_source':True}
    return c


class Full36Policy(AlignedClosePolicy):
    def set_goal(self,category):
        anchor=None if self.checker.anchor is None else self.checker.anchor.copy()
        original_anchor=None if self.start_prior_anchor is None else self.start_prior_anchor.copy()
        reference=self.odometry.reference;native_reference=self.odometry.native_reference
        # The parent enforces confirmed stopped arrival, retains pose/map and
        # their original evidence timestamps, and changes the command epoch.
        super().set_goal(category)
        # The stopped source frame is already a valid motion reference. A
        # stage-2 handover cannot discard it and wait for a new spin to init.
        self.odometry.reference=reference;self.odometry.native_reference=native_reference
        self.checker.anchor=anchor;self.start_prior_anchor=original_anchor
        self.stage=2;self.status='continuous_stopped_forward_revalidation'
        self.close_peek=None;self.close_peek_done=True
        self.semantic_pause_started=None;self.view_pause_until=None

    def step_native(self,frame,applied_vw=(0.,0.)):
        result=super().step_native(frame,applied_vw)
        result.update(goal_profile='full36_close_v3',goal_category=self.category,
            prior_anchor_se2=None if self.checker.anchor is None else self.checker.anchor.tolist(),
            continuous_leg_retains_original_start_prior=True)
        return result
