"""Run inside the Noetic container; translate synchronized predicted geometry to ROS."""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import numpy as np
from scipy.spatial.transform import Rotation

from .contracts import load_config
from .geometry import camera_intrinsics
from .protocol import receive_packet, send_packet


def parameters(config, scratch):
    k, p, g = camera_intrinsics(config["camera"]), config["planner"], config["geometry"]
    radius = p["robot_circumscribed_radius_m"]
    return {
        "is_real_world":True, "enable_trajectory_planner":False,
        "robot_radius":radius, "safety_margin":p["safety_margin_m"],
        "robot_footprint_xy":p["robot_footprint_xy_m"],
        "waypoint_tolerance_m":config["execution"]["waypoint_tolerance_m"],
        "path_commit_target_shift_m":p.get("path_commit_target_shift_m",.20),
        "frontier_commit_match_m":p.get("frontier_commit_match_m",.20),
        "sdf_map/ray_mode":0, "sdf_map/resolution":p["resolution_m"],
        "sdf_map/map_size_x":p["map_size_m"], "sdf_map/map_size_y":p["map_size_m"],
        "sdf_map/obstacles_inflation":radius+p["safety_margin_m"], "sdf_map/local_bound":5.,
        "sdf_map/p_hit":.90,"sdf_map/p_miss":.48,"sdf_map/p_min":.10,"sdf_map/p_max":.98,
        "sdf_map/p_occ":.80,"sdf_map/max_ray_length":g["max_depth_m"],
        "sdf_map/optimistic":False,"sdf_map/signed_dist":False,
        "map_ros/cx":float(k[0,2]),"map_ros/cy":float(k[1,2]),
        "map_ros/fx":float(k[0,0]),"map_ros/fy":float(k[1,1]),
        "map_ros/depth_filter_maxdist":g["max_depth_m"],"map_ros/depth_filter_mindist":g["min_depth_m"],
        "map_ros/depth_filter_margin":2,"map_ros/filter_min_height":p["filter_min_height_m"],
        "map_ros/filter_max_height":p["filter_max_height_m"],"map_ros/k_depth_scaling_factor":1000.,
        "map_ros/skip_pixel":2,"map_ros/frame_id":"episode","map_ros/virtual_ground_height":-.34,
        "map_ros/depth_is_metric":True,"map_ros/fixed_camera":True,
        "exploration/policy":2,"exploration/sigma_threshold":.015,
        "exploration/max_to_mean_threshold":1.10,"exploration/max_to_mean_percentage":.90,
        "exploration/tsp_dir":str(scratch),
        "frontier/cluster_min":2,"frontier/cluster_size_xy":.65,
        "frontier/min_view_finish_fraction":.2,"frontier/min_contain_unknown":30,
        "object/min_observation_num":2,"object/fusion_type":1,"object/use_observation":True,
        "object/vis_cloud":False,"object/approach_distances":[p["target_standoff_m"],p["target_standoff_m"]+.1],
        "perception_utils/left_angle":float(np.deg2rad(config["camera"]["hfov_deg"])/2),
        "perception_utils/right_angle":float(np.deg2rad(config["camera"]["hfov_deg"])/2),
        "perception_utils/max_dist":4.,"perception_utils/vis_dist":1.,
        "astar/lambda_heu":1.,"astar/resolution_astar":.05,"astar/allocate_num":50000,
        "allocate_num":10000,"max_vel":.18,"max_acc":.6,"wheel_base":.3260039520263672,
    }


def main():
    import rospy
    from std_msgs.msg import Header
    from sensor_msgs.msg import Image
    from sensor_msgs.point_cloud2 import create_cloud_xyz32
    from nav_msgs.msg import Odometry
    from plan_env.msg import MultipleMasksWithConfidence
    from kitchen_planner.srv import GetPlan, GetPlanRequest
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket",type=Path,required=True)
    parser.add_argument("--config",type=Path)
    args=parser.parse_args()
    config=load_config(args.config)
    args.socket.parent.mkdir(parents=True,exist_ok=True)
    if args.socket.exists():
        raise RuntimeError("Planner socket already exists; check its owner before removing")
    scratch=args.socket.parent/"tsp"
    scratch.mkdir(exist_ok=True)
    rospy.init_node("kitchen_rpc",disable_signals=True)
    for key,value in parameters(config,scratch).items():
        rospy.set_param("/kitchen_planner/"+key,value)
    children=[]
    def cleanup(*unused):
        for child in children:
            if child.poll() is None: child.terminate()
        raise SystemExit()
    signal.signal(signal.SIGTERM,cleanup)
    signal.signal(signal.SIGINT,cleanup)
    try:
        children.append(subprocess.Popen(["rosrun","kitchen_planner","kitchen_planner_node"]))
        children.append(subprocess.Popen(["rosrun","lkh_mtsp_solver","tsp_node",
            "_exploration/tsp_dir:="+str(scratch)]))
        rospy.wait_for_service("/kitchen_planner/get_plan",timeout=60)
        get_plan=rospy.ServiceProxy("/kitchen_planner/get_plan",GetPlan,persistent=True)
        with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as listener:
            listener.bind(str(args.socket)); args.socket.chmod(0o660); listener.listen(1)
            print(json.dumps({"ready":True,"socket":str(args.socket)}),flush=True)
            while True:
                connection,_=listener.accept()
                with connection:
                    while True:
                        try: metadata,arrays=receive_packet(connection)
                        except EOFError: break
                        try:
                            if metadata.get("op") != "plan" or metadata.get("geometry_source") not in ("rgb_metric_pnp","rgb_droid"):
                                raise ValueError("Expected RGB-derived geometry request")
                            expected={"depth_m","map_from_camera","map_from_base"} | {f"cloud_{i}" for i in range(len(metadata["objects"]))}
                            if set(arrays)!=expected: raise ValueError("Unexpected planner arrays")
                            request=GetPlanRequest()
                            request.reset=metadata["reset"]; request.sequence=metadata["sequence"]
                            request.itm_score=metadata["itm_score"]
                            request.confidence_threshold=metadata["confidence_threshold"]
                            recovery=metadata.get("recovery") or {}
                            request.release_path=bool(recovery.get("release_path",False))
                            avoid=recovery.get("avoid_frontier_xy")
                            request.avoid_frontier=avoid is not None
                            if avoid is not None:
                                if len(avoid)!=2 or not np.isfinite(avoid).all(): raise ValueError("Invalid recovery frontier")
                                request.avoid_frontier_point.x,request.avoid_frontier_point.y=avoid
                            request.include_maps=bool(metadata.get("include_maps",False))
                            stamp=rospy.Time.now()
                            header=Header(stamp=stamp,frame_id="episode")
                            depth=np.asarray(arrays["depth_m"],dtype="<f4")
                            if depth.shape!=(480,640): raise ValueError("Invalid predicted depth dimensions")
                            request.predicted_depth=Image(header=header,height=480,width=640,
                                encoding="32FC1",is_bigendian=0,step=2560,data=depth.tobytes())
                            for key,attribute in [("map_from_camera","predicted_camera_pose"),("map_from_base","predicted_base_pose")]:
                                transform=arrays[key]
                                if transform.shape!=(4,4) or not np.isfinite(transform).all(): raise ValueError("Invalid predicted pose")
                                odom=Odometry(header=header)
                                odom.pose.pose.position.x,odom.pose.pose.position.y,odom.pose.pose.position.z=transform[:3,3]
                                rotation_factory=getattr(Rotation,"from_matrix",None) or Rotation.from_dcm
                                q=rotation_factory(transform[:3,:3]).as_quat()
                                odom.pose.pose.orientation.x,odom.pose.pose.orientation.y,odom.pose.pose.orientation.z,odom.pose.pose.orientation.w=q
                                setattr(request,attribute,odom)
                            request.objects=MultipleMasksWithConfidence()
                            for i,obj in enumerate(metadata["objects"]):
                                cloud=arrays[f"cloud_{i}"]
                                if cloud.ndim!=2 or cloud.shape[1]!=3 or not np.isfinite(cloud).all() or obj["label_index"] not in range(5):
                                    raise ValueError("Invalid predicted object point cloud")
                                request.objects.point_clouds.append(create_cloud_xyz32(header,cloud.tolist()))
                                request.objects.confidence_scores.append(obj["score"])
                                request.objects.label_indices.append(obj["label_index"])
                            response=get_plan(request)
                            snapshots={}
                            if request.include_maps:
                                shape=(response.map_width,response.map_height)
                                snapshots={"occupancy":np.asarray(response.map_occupancy,dtype=np.int8).reshape(shape),
                                    "inflated":np.asarray(response.map_inflated,dtype=np.int8).reshape(shape),
                                    "origin_xy":np.array([response.map_origin.x,response.map_origin.y]),
                                    "resolution_m":np.array(response.map_resolution_m)}
                            send_packet(connection,{"sequence":response.sequence,"exploration_result":response.exploration_result,
                                "path_xy":[[p.pose.position.x,p.pose.position.y] for p in response.path.poses],
                                "path_complete":response.path_complete,
                                "target_reliable":response.target_reliable,
                                "target_xy":[response.target_center.x,response.target_center.y],
                                "clearance_forward_m":response.clearance_forward_m,
                                "clearance_backward_m":response.clearance_backward_m,"rotation_safe":response.rotation_safe,
                                "path_version":response.path_version,"path_event":response.path_event,
                                "frontier_centers":[[p.x,p.y] for p in response.frontier_centers],
                                "obstacle_distance_m":response.obstacle_distance_m},snapshots)
                        except Exception as error:
                            send_packet(connection,{"error":type(error).__name__+": "+str(error)})
    finally:
        args.socket.unlink(missing_ok=True)
        for child in children:
            if child.poll() is None: child.terminate()
        for child in children:
            try: child.wait(timeout=10)
            except subprocess.TimeoutExpired: child.kill(); child.wait()


if __name__=="__main__": main()
