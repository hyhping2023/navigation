"""Summarize the selected live opening trace and bound the parked chassis clearance."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def rotation(deg):
    t=np.deg2rad(deg)
    return np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])


def rectangle(x0,y0,x1,y1):
    return np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]])


def clearance(plan,observed_angle):
    # The SDK chassis CAD bounds come from kitchen_benchmark/tasks/reach.py.
    dock_rotation=rotation(plan["yaw_deg"])
    base=rectangle(-.29850,-.22814,.27750,.22786)@dock_rotation.T+plan["dock_offset_m"]
    hinge=np.array([-.166,.184])
    # Broad rectangles cover the complete panel/liner, mounting plates, posts and rail.
    parts=[rectangle(-.164,.180,.166,.2125),rectangle(.1035,.2115,.1305,.2165),
           rectangle(.108,.2135,.126,.2605),rectangle(.105,.248,.129,.272)]
    max_radius=max(np.linalg.norm(p-hinge,axis=1).max() for p in parts)
    step=.1
    lower_bound=np.inf
    for deg in np.arange(0,np.ceil(observed_angle)+step/2,step):
        r=rotation(deg)
        axes=np.column_stack((dock_rotation,r))
        base_span=base@axes
        for part in parts:
            door_span=((part-hinge)@r.T+hinge)@axes
            # Separation between two projections lower-bounds Euclidean distance.
            gap=np.maximum(base_span.min(0)-door_span.max(0),door_span.min(0)-base_span.max(0))
            lower_bound=min(lower_bound,gap.max())
    # Every point sweeps <= radius*half_step between a sample and its nearest neighbor.
    return float(lower_bound-max_radius*np.deg2rad(step/2))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--trace",type=Path,default=ROOT/"validation/fridge_pull.json")
    parser.add_argument("--out",type=Path,default=ROOT/"validation/fridge_opening.json")
    args=parser.parse_args()
    trace=json.loads(args.trace.read_text())
    plan=json.loads((ROOT/"validation/fridge_ik.json").read_text())
    assert trace["pass"] and trace["scene_file"]=="scene/kitchen.usda"
    asset=ROOT/"assets/fridge.usda"
    sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    assert trace["fridge_sha256"]==sha(asset) and trace["plan_sha256"]==sha(ROOT/"validation/fridge_ik.json")
    phases={}
    for name in ["pull","hold"]:
        rows=[r for r in trace["trace"] if r["phase"]==name]
        phases[name]=dict(steps=len(rows),duration_s=len(rows)*trace["dt"],
            bilateral_contact_steps=sum(min(r["left_pad_N"],r["right_pad_N"])>.04 for r in rows),
            minimum_per_finger_point_force_N=[min(r[k] for r in rows) for k in ["left_pad_N","right_pad_N"]],
            observed_angle_range_deg=[min(r["door_deg"] for r in rows),max(r["door_deg"] for r in rows)])
    drift={name:float(np.linalg.norm(np.array(trace["tomato_initial_in_case_m"][name])-pos))
           for name,pos in trace["tomato_held_in_case_m"].items()}
    receipt=dict(
        passed=True,stage=trace["scene_file"],asset="assets/fridge.usda",prim="/Models/Fridge",
        stage_instance="/World/KitchenFrame/Items/Fridge",fridge_origin_layout_m=plan["fridge_origin_m"],
        body_width_depth_height_m=[.34,.36,.42],overall_depth_including_handle_m=.452,
        hinge=dict(count=1,type="passive revolute",axis="Z",limits_deg=[0,102],
                   pivot_in_fridge_m=[-.166,.184,.210],door_mass_kg=1.3),
        handle=dict(shape="vertical U",closed_rail_center_in_fridge_m=[.117,.260,.215],rail_diameter_m=.024,
                    clear_gap_behind_rail_m=.0355,clear_length_between_posts_m=.105),
        tomato_bottom_origins_in_fridge_m=[[-.067,.080,.145],[.067,.080,.145]],tomato_displacement_m=drift,
        robot=dict(side=plan["side"],chassis_origin_layout_m=[*plan["dock_xy_layout_m"],0],
                   chassis_yaw_layout_deg=plan["yaw_deg"],
                   arm_plan="validation/fridge_ik.json",full_joint_start_and_hold=str(args.trace.relative_to(ROOT))),
        procedure="Initialize the parked robot once at a 65 mm pregrasp. PhysX advances the entire composed kitchen at 120 Hz. Only robot arm and finger joints receive commands. The refrigerator hinge receives none.",
        observed=dict(initial_deg=trace["initial_door_deg"],held_deg=trace["held_door_deg"],peak_deg=trace["peak_door_deg"],
                      contact_threshold_N=.04,contact=phases,other_robot_contacts_above_threshold=trace["non_grip_contacts_peak_N"],
                      cad_swept_chassis_planar_clearance_lower_bound_m=clearance(plan,trace["peak_door_deg"])),
        trace=str(args.trace.relative_to(ROOT)),held_static_pose="validation/"+trace["held_pose"],cad_pose_bodies=len(trace["captured_bodies"]),
        sha256=dict(fridge=trace["fridge_sha256"],robot=trace["robot_sha256"],plan=trace["plan_sha256"],
                    scene=trace["stage_sha256"],trace=sha(args.trace),pose=sha(ROOT/"validation"/trace["held_pose"])))
    args.out.write_text(json.dumps(receipt,indent=2)+"\n")


if __name__=="__main__":
    main()
