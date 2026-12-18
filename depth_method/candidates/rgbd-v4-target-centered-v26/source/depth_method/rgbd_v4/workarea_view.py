"""One observed work-area definition, with conservative clipping provenance.

A clipped accessory is not a clipped work surface. But trimming a mask is not
proof of completeness: a previously complete measured extent must still fit
inside the current work-area observation. This is an additional veto, never a
replacement for current depth, instance association or stopped consensus.
"""
import copy
from .associated_surface import SurfaceRegionTrack
from .task_region import workarea_mask
from .staging_plan import predicted_extent


class WorkareaViewTrack(SurfaceRegionTrack):
    def __init__(self,*args):
        super().__init__(*args)
        self.full_instance_extent=None

    def _prepare_observation(self,mask,frame,pose):
        raw,_=super()._prepare_observation(mask,frame,pose)
        working=workarea_mask(mask,self.category)
        bounds,_=super()._prepare_observation(working,frame,pose)
        complete=raw['complete_view']
        coverage=dict(available=False,reason='raw_instance_complete' if complete else 'no_complete_extent')
        # Keep a full-instance ancestor; clipped observations cannot bootstrap
        # or gradually shrink the completeness reference.
        if not complete and bounds['complete_view'] and self.full_instance_extent is not None:
            saved=self.view_extent
            try:
                self.view_extent=self.full_instance_extent
                coverage=predicted_extent(self,pose[:2],pose[2],self.op['staging_view_border_fraction'])
            finally:self.view_extent=saved
            if coverage.get('fits') and not (raw['crop']['top'] or raw['crop']['bottom']):
                lo,hi=coverage['horizontal_bounds_fraction'];w=frame.rgb.shape[1]
                x0,_,x1,_=bounds['bounds'];border=self.op['staging_view_border_fraction']
                complete=bool(x0/w-border<=lo and hi<=(x1+1)/w+border)
        bounds.update(complete_view=bool(bounds['complete_view'] and complete),
            raw_bounds=raw['bounds'],raw_crop=raw['crop'],raw_complete_view=raw['complete_view'],
            workarea_complete=bool(bounds['complete_view']),extent_coverage=coverage,
            completeness_basis='current_workarea_with_full_instance_ancestor' if complete and not raw['complete_view'] else 'raw_instance_bounds')
        return bounds,working

    def update_native(self,frame,pose,detections,**kwargs):
        prior=getattr(self,'view_extent',None)
        accepted=super().update_native(frame,pose,detections,**kwargs)
        if accepted:
            if self.latest_observation.get('raw_complete_view',False):
                self.full_instance_extent=copy.deepcopy(self.view_extent)
            else:
                # Predictions retain measured full provenance, not a chain of
                # successively cropped images. Target geometry still uses the
                # two current, associated, stopped RGB-D measurements.
                self.view_extent=copy.deepcopy(self.full_instance_extent or prior)
        return accepted
