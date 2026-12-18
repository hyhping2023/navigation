"""Analytic controls for source-backed startup/depth partition boundaries."""
from dataclasses import replace
import argparse
import json
from pathlib import Path
import shutil
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"vlm_memory_lab/src"))
from vlm_memory_lab.geometry.free_volume import FreeVolumeMemory,box_vertices
from vlm_memory_lab.geometry.initial_cover import FixedInitialClearance,InitialDepthCover


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--selective-volume",action="store_true")
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
    Memory=FreeVolumeMemory
    if a.selective_volume:
        from vlm_memory_lab.geometry.selective_volume import SelectiveFreeVolumeMemory
        Memory=SelectiveFreeVolumeMemory
    k=np.array([[30.,0,40],[0,30.,40],[0,0,1.]])
    e=np.array([[0.,0,1.,-1.4],[-1.,0,0,0],[0,-1.,0,.6],[0,0,0,1.]])
    def empty():return Memory("analytic",k,e)
    prior=FixedInitialClearance("analytic","synthetic_initial_condition",1.,3.,(0,0),.5,(.02,1.15),0.)
    cube=box_vertices([-.1,-.1,.3],[.1,.1,.6])
    def query(cover,vertices=cube,now=1.,horizon=.5,anchor="analytic",static=True):
        return cover.prove(vertices,now,horizon_s=horizon,anchor_id=anchor,static_scene=static,
            query_origin_xy=[0,0],query_position_budget_m=0.,query_yaw_budget_rad=0.)
    checks={}
    def check(n,c):checks[n]=bool(c)
    plain=InitialDepthCover(empty(),prior)
    check("complete_initial_volume_positive",query(plain)["geometry_supported"])
    check("unknown_volume_not_inferred_from_absence",not query(InitialDepthCover(empty()))["geometry_supported"])
    check("full_cylinder_height_required",not query(plain,box_vertices([-.1,-.1,1.1],[.1,.1,1.16]))["geometry_supported"])
    check("below_contact_boundary_not_implicitly_free",not query(plain,box_vertices([-.1,-.1,.019],[.1,.1,.03]))["geometry_supported"])
    check("outside_initial_radius_unknown",not query(plain,box_vertices([.49,-.1,.3],[.51,.1,.6]))["geometry_supported"])
    check("initial_observation_cannot_be_used_before_time",not query(plain,now=.9)["geometry_supported"])
    check("initial_deadline_covers_complete_stop",not query(plain,now=2.6)["geometry_supported"])
    check("static_prior_cannot_cover_dynamic_condition",not query(plain,static=False)["geometry_supported"])
    check("wrong_anchor_denies_both_channels",not query(plain,anchor="other")["geometry_supported"])
    # A labelled side-facing analytic camera has valid right-hand pixels only;
    # it cannot prove the whole query, while the left setup prior can complete it.
    side_e=np.array([[1.,0,0,0],[0,0,1.,-1.4],[0,-1.,0,.6],[0,0,0,1.]])
    measured=Memory("analytic",k,side_e)
    plane=np.full((80,80),2.5,np.float32);plane[:,:40]=np.nan
    measured.add(plane,[0,0,0],1.,1,
        anchor_id="analytic",tracking_valid=True,position_budget_m=0.,yaw_budget_rad=0.)
    clipped=replace(prior,front_limit_x_m=.05)
    cover=InitialDepthCover(measured,clipped)
    good=query(cover)
    check("mixed_cover_has_prior_and_measured_leaves",good["geometry_supported"] and good["prior_leaves"]>0 and good["depth_leaves"]>0)
    # Remove the sole measured witness. A tiny missing part is still a failure;
    # no 99-percent-coverage threshold is permitted.
    missing=InitialDepthCover(empty(),replace(prior,front_limit_x_m=.099))
    check("thin_unproved_strip_is_not_rounded_to_free",not query(missing)["geometry_supported"])
    constrained=InitialDepthCover(measured,clipped,maximum_nodes=1)
    check("partition_budget_exhaustion_denies_authority",query(constrained)["reason"]=="partition_budget_exhausted")
    leaf_volume=sum(float(np.prod(np.array(l["high_m"])-l["low_m"])) for l in good["leaves"])
    check("positive_leaves_cover_entire_volume",np.isclose(leaf_volume,np.prod(np.ptp(cube,axis=0))))
    check("query_does_not_refresh_source_times",all(l["observed_s"]==1. for l in query(cover,now=1.2)["leaves"]))
    check("query_cannot_cache_past_source_deadline",not query(cover,now=4.)["geometry_supported"])
    low_prior=replace(clipped,front_crop_exempt_below_z_m=.1)
    low_cover=InitialDepthCover(empty(),low_prior)
    low=box_vertices([-.1,-.1,.06],[.1,.1,.1])
    low_result=query(low_cover,low)
    check("low_blind_band_keeps_explicit_prior_source",low_result["geometry_supported"] and
        low_result["depth_leaves"]==0 and all(x["kind"]=="privileged_fixed_setup_prior" for x in low_result["leaves"]))
    upper=box_vertices([.06,-.1,.1],[.1,.1,.2])
    check("low_prior_does_not_free_unknown_upper_volume",not query(low_cover,upper)["geometry_supported"])
    taller=box_vertices([-.1,-.1,.06],[.1,.1,.2])
    tall_result=query(InitialDepthCover(measured,low_prior),taller)
    check("height_split_covers_complete_interface",tall_result["geometry_supported"] and
        any(l["high_m"][2]==.1 for l in tall_result["leaves"]) and any(l["low_m"][2]==.1 for l in tall_result["leaves"]) and
        np.isclose(sum(float(np.prod(np.array(l["high_m"])-l["low_m"])) for l in tall_result["leaves"]),np.prod(np.ptp(taller,axis=0))))
    check("low_band_expiry_requires_stop",not query(low_cover,low,now=2.6)["geometry_supported"])
    low_cover.veto_initial_prior(np.array([[.2,.1,.08]]),1.1,2)
    check("low_band_occupied_return_revokes_initial_prior",low_cover.prior_revoked and not query(low_cover,low,now=1.1)["geometry_supported"])
    caller_center=[0.,0.]
    immutable=replace(prior,center_xy=caller_center);caller_center[0]=.8
    check("caller_cannot_mutate_fixed_initial_origin",immutable.center_xy==(0.,0.))
    original=(prior.center_xy,prior.valid_until_s,len(plain.depth.frames))
    plain.record_pose([.8,0,0],1.1,1)
    check("recorded_path_does_not_expand_or_renew_prior",original==(prior.center_xy,prior.valid_until_s,len(plain.depth.frames)))
    check("trajectory_alone_is_not_free",not query(plain,box_vertices([.7,-.1,.3],[.9,.1,.6]),now=1.1)["geometry_supported"])
    veto=InitialDepthCover(empty(),prior);veto.veto_initial_prior(np.array([[.3,.3,.4]]),1.1,2)
    veto.record_pose([0,0,0],1.2,3)
    check("occupied_contradiction_permanently_revokes_prior",veto.prior_revoked and not query(veto,now=1.2)["geometry_supported"])
    measured.invalidate()
    check("tracking_loss_blocks_initial_prior_too",not query(cover)["geometry_supported"])
    check("all_nominal_results_deny_motor_authority",not good["motion_authorized"] and not query(plain)["motion_authorized"])
    result={"scope":"labelled analytic contract controls only, not classroom observations","selective_volume":a.selective_volume,"checks":checks,"all_checks_passed":all(checks.values()),"mixed_example":good}
    (a.output_dir/"initial_cover_contract.json").write_text(json.dumps(result,indent=2)+"\n")
    for s in [Path(__file__),ROOT/"vlm_memory_lab/src/vlm_memory_lab/geometry/initial_cover.py"]:shutil.copy2(s,a.output_dir/s.name)
    print(json.dumps({"checks":checks},indent=2))
    return 0 if all(checks.values()) else 2


if __name__=="__main__":raise SystemExit(main())
