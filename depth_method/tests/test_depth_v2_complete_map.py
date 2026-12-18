"""Complete valid depth returns participate in current hits AND loop rebuilds."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from femto_dev.stage2_nav3d import load_nav3d
from rgbdnav.contracts import RGBDFrame,project_depth,base_from_optical,pose_matrix,transform
from rgbd_v2.evidence_map import DepthV2EvidenceMap


def fixture(graph=None):
    c=load_nav3d(Path(__file__).resolve().parents[1]/'config/femto_depth_v2_full_v1.json')
    c['mapping']['extent_m']=4.;g=DepthV2EvidenceMap(c,graph)
    z=np.full((512,512),np.nan,np.float32)
    # Isolated off-stride points would disappear with a 3-pixel sampler.
    z[257,257]=1.;z[263,251]=1.2
    return c,g,z


def frame(z,sequence):
    return RGBDFrame(np.zeros((512,512,3),np.uint8),z,sequence*.1,sequence*.1,sequence*.1,sequence)


def test_off_stride_single_returns_keep_their_full_uncertainty_voxels():
    c,g,z=fixture();g.integrate(frame(z,0),np.zeros(3))
    assert g.full_return_stats['valid_return_points']==2 and g.full_return_stats['pixel_stride']==1
    points=project_depth(z,g.camera,stride=1);matrix=base_from_optical(g.camera)
    world=transform(points,matrix)
    indices=np.column_stack((g.cells(world[:,:2]),np.floor((world[:,2]-g.p['z_min_m'])/g.z_resolution).astype(int)))
    assert g.occupied[tuple(indices.T)].all()
    assert not np.isfinite(g.free_at).any()
    assert (g.lazy_last_hit_sequence[g.occupied]==0).all()


def test_repeated_hit_updates_full_source_sequence_without_clearing_it():
    _,g,z=fixture();g.integrate(frame(z,0),np.zeros(3));before=g.occupied.copy()
    g.integrate(frame(z,1),np.zeros(3))
    assert g.occupied[before].all()
    assert (g.lazy_last_hit_sequence[before]==1).all()


def test_loop_rebuild_uses_full_returns_and_keeps_original_source_times():
    class Graph:
        correction_revision=0;anchor_id=0
        def source_pose(self,anchor,pose):return np.asarray(pose)+[.3,0,0]
    graph=Graph();_,g,z=fixture(graph);g.integrate(frame(z,0),np.zeros(3))
    before=g.occupied.copy();graph.correction_revision=1
    g.integrate(frame(z,1),np.array([.3,0,0]))
    assert g.geometry_epoch==1 and g.rebuilds==1
    assert not g.occupied[before].any()
    assert g.archive[0][0]==0. and g.sources[0].time_s==0.
    assert len(g.sources)==2 and g.full_return_stats['valid_return_points']==2
