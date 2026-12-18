"""An independently verified, fixed startup volume, never a camera-map label."""
import numpy as np


REVISION='rgbd-v2-verified-start-20mm-v1'


class FixedStartPointVeto:
    """All-return veto, independent of fine-index storage; supplies no freedom."""
    def __init__(self,config):
        record=certificate(config)
        self.receipt=None if record is None else record['setup_receipt_sha256']
        self.maximum_sources=config['development']['stage2_navigation']['evidence']['maximum_sources']
        self.sequences=set();self.expected=set();self.replayed=set();self.lost_history=False
        self.epoch=None;self.anchor=None;self.empty=True;self.complete=False;self.authoritative=False

    @staticmethod
    def root_anchor(grid):
        slam=grid.slam
        if slam is None:return None
        if getattr(slam,'keyframes',None):origin=slam.keyframes[0].odom_pose
        elif len(getattr(slam,'odoms',[])):origin=slam.odoms[0]
        else:return None
        return np.asarray(slam.source_pose(0,origin),float)

    def begin_rebuild(self,grid):
        retained={s.sequence for s in grid.sources}
        self.authoritative=bool(self.complete and not self.lost_history and self.sequences<=retained)
        self.expected=self.sequences.copy();self.replayed=set();self.complete=False
        self.anchor=self.root_anchor(grid);self.epoch=grid.geometry_epoch;self.empty=True

    def update(self,grid,points,sequence):
        if self.epoch is None:
            self.epoch=grid.geometry_epoch;self.anchor=self.root_anchor(grid)
            # A restored or truncated prefix must not be mistaken for a fresh
            # complete observation stream beginning at the original start.
            self.authoritative=bool(sequence==0 and grid.geometry_epoch==0 and self.anchor is not None)
        if self.epoch!=grid.geometry_epoch or self.anchor is None:return
        points=np.asarray(points,float)
        selected=(points[:,2]>=.02-1e-12)&(points[:,2]<=1.15+1e-12)
        delta=points[selected,:2]-self.anchor[:2]
        if (np.sum(delta*delta,axis=1)<=(.5+1e-6)**2).any():self.empty=False
        if self.authoritative and sequence in self.expected:self.replayed.add(int(sequence))
        if len(self.sequences)<self.maximum_sources:self.sequences.add(int(sequence))
        elif sequence not in self.sequences:self.lost_history=True

    def finish(self,grid):
        self.complete=bool(self.authoritative and self.epoch==grid.geometry_epoch and
                           self.anchor is not None and self.expected<=self.replayed)
        # Current-geometry accumulation continues without retaining image
        # payloads; after any source eviction the next rebuild must refuse.
        if self.complete:self.replayed.clear();self.expected.clear()

    def matches(self,grid,anchor):
        record=certificate(grid.config)
        return bool(record is not None and record['setup_receipt_sha256']==self.receipt and self.complete and
            self.empty and self.epoch==grid.geometry_epoch and anchor is not None and
            np.max(abs(np.asarray(anchor)-self.anchor))<=1e-9)


def certificate(config):
    settings=config['development']['stage2_navigation'].get('depth_v2',{})
    contract=settings.get('verified_start',{})
    record=settings.get('verified_start_certificate',{})
    if not contract.get('enabled',False):return None
    if (contract.get('revision')!=REVISION or record.get('revision')!=REVISION or
            record.get('verified') is not True or record.get('radius_m')!=.5 or
            record.get('z_bounds_m')!=[.02,1.15] or record.get('support_verified') is not True or
            not isinstance(record.get('setup_receipt_sha256'),str) or len(record['setup_receipt_sha256'])!=64):
        return None
    return record


def contains(config,vertices,anchor):
    record=certificate(config)
    if record is None or anchor is None:return False
    vertices=np.asarray(vertices,float)
    return bool(np.isfinite(vertices).all() and
                (vertices[:,2]>=.02-1e-12).all() and (vertices[:,2]<=1.15+1e-12).all() and
                (np.linalg.norm(vertices[:,:2]-np.asarray(anchor)[:2],axis=1)<=.5+1e-12).all())


def complete_nominal_empty(grid,anchor):
    """A cached full-source veto check, scoped to a verified static start."""
    if grid.config['development']['stage2_navigation']['depth_v2'].get('rebuild_start_obstacle_veto',False):
        return grid.fixed_start_point_veto.matches(grid,anchor)
    slices=getattr(grid,'height_slices',None);record=certificate(grid.config)
    if (record is None or anchor is None or slices is None or
            getattr(grid,'complete_envelope_slice_revision',None)!=slices.revision):return False
    stream_enabled=grid.config['development']['stage2_navigation']['depth_v2'].get('incremental_start_obstacle_veto',False)
    stream_key=(grid.geometry_epoch,id(slices),tuple(np.asarray(anchor,float)),record['setup_receipt_sha256'])
    stream=getattr(grid,'verified_start_veto_stream',None)
    if stream_enabled and stream is not None and stream['key']==stream_key and stream['revision']==slices.revision:
        return stream['empty']
    if not slices.complete:return False
    key=(grid.geometry_epoch,slices.revision,tuple(np.asarray(anchor,float)),
         record['setup_receipt_sha256'])
    if getattr(grid,'verified_start_nominal_empty_key',None)==key:
        return grid.verified_start_nominal_empty
    empty=True
    for chunk in slices.chunks:
        points=chunk['points'];selected=(points[:,2]>=.02)&(points[:,2]<=1.15)
        xy=points[selected,:2]-np.asarray(anchor)[:2]
        if (np.sum(xy*xy,axis=1)<=.5**2+1e-12).any():empty=False;break
    grid.verified_start_nominal_empty_key=key;grid.verified_start_nominal_empty=empty
    if stream_enabled:grid.verified_start_veto_stream=dict(key=stream_key,empty=empty,revision=slices.revision,anchor=np.asarray(anchor,float).copy())
    return empty


def update_start_obstacle_veto(grid,points):
    """Append every new raw return to a previously complete fixed-domain veto.

    This is a monotone occupied-point test, not free evidence. It survives
    storage overflow only after a complete prefix was checked, and is invalid
    for any new anchor, source-index object or geometry epoch.
    """
    stream=getattr(grid,'verified_start_veto_stream',None);slices=getattr(grid,'height_slices',None)
    if stream is None or slices is None or stream['key'][:2]!=(grid.geometry_epoch,id(slices)):return
    points=np.asarray(points,float);selected=(points[:,2]>=.02)&(points[:,2]<=1.15)
    xy=points[selected,:2]-stream['anchor'][:2]
    if (np.sum(xy*xy,axis=1)<=.5**2+1e-12).any():stream['empty']=False
    stream['revision']=slices.revision
