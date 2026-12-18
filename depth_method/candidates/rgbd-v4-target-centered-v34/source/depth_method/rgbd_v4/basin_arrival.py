"""Confirm current basin identity/depth without restamping complete geometry."""
import math
from .approach import Confirmation


def basin_arrival(live,gap,settings,maximum_reference_age_s):
    geometry_age=live.get('source_age_s',math.inf)
    identity_age=live.get('identity_age_s',math.inf)
    reference=bool(live.get('horizontal_complete') and 0<=geometry_age<=maximum_reference_age_s)
    identity=bool(live.get('valid') and live.get('identity_source_sequence') is not None and
        0<=identity_age<=settings['local_source_age_s'])
    centered=bool(reference and identity and abs(live.get('center_error',math.inf))<=settings['horizontal_center_tolerance'])
    near=bool(gap.get('valid') and gap.get('associated_with_target') and
        settings['minimum_gap_m']<=gap.get('front_gap_m',math.inf)<=settings['maximum_gap_m'])
    return dict(eligible=bool(reference and identity and centered and near),
        identity_current=identity,complete_geometry_reference_valid=reference,
        centered=centered,near=near,reference_geometry_age_s=geometry_age,
        current_identity_age_s=identity_age,geometry_timestamp_restamped=False,
        current_partial_identity_allowed=True,surface_normal_checked=False,exact_lateral_pose_checked=False)


class BasinConfirmation(Confirmation):
    def update(self,stamp,stopped,assessment,live):
        source=live.get('identity_source_sequence')
        if not stopped or not assessment['eligible'] or source is None:
            self.reset();return False
        if self.since is None:self.since=stamp
        # These are actual identity observations, never fabricated geometry IDs.
        self.sources.add(source)
        return bool(stamp-self.since>=self.p['confirmation_s']-1e-9 and
            len(self.sources)>=self.p['minimum_confirmation_sources'])
