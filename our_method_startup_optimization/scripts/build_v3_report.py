"""Embed actual continuous-navigation videos, semantic maps and physical traces."""
import argparse
import base64
from collections import Counter
import html
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from rgbnav.evaluation import read_json, write_json, summarize, motion_statistics, yaw, wrap


def uri(path, mime="image/png"):
    return f"data:{mime};base64,"+base64.b64encode(Path(path).read_bytes()).decode()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation",type=Path,required=True)
    args=parser.parse_args()
    root=args.evaluation.resolve()
    subprocess.run([sys.executable,"-m","rgbnav.report","--evaluation",str(root),"--videos"],check=True)
    summary,manifest=summarize(root),read_json(root/"manifest.json")
    v5=manifest.get("implementation")=="our_method_rgb_v5"
    v4=manifest.get("implementation") in ("our_method_rgb_v4","our_method_rgb_v5")
    version=manifest['adapter_config'].get('method_revision','v5') if v5 else "v4" if v4 else "v3"
    station_analysis={}
    if manifest['adapter_config'].get('waypoints',{}).get('enabled',False):
        subprocess.run([sys.executable,'scripts/analyze_waypoint_runs.py','--evaluation',str(root)],check=True)
        station_analysis={r['id']:r for r in read_json(root/'waypoint_analysis.json')['records']}
    audit_file=root/("curved_path_audit.json" if v5 else "lattice_path_audit.json")
    path_audit=read_json(audit_file) if audit_file.exists() else None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    cards,records,table=[],[],[]
    for number,result in enumerate(summary["results"],1):
        key=result["id"];folder=root/"episodes"/key
        trajectory=np.load(folder/"trajectory.npz",allow_pickle=False)
        states,commands=trajectory["states"],trajectory["commands"]
        obs=[json.loads(line) for line in (folder/"observations.jsonl").read_text().splitlines()]
        predictions=[o["policy_prediction"] for o in obs]
        reasons=Counter(o["reason"] for o in predictions)
        dt=np.diff(commands[:,1])
        forward=float(dt[commands[:-1,6]>.005].sum())
        backward=float(dt[commands[:-1,6]<-.005].sum())
        diagnostics=root/"policy_outputs"/f"episode_{number:03d}_{result['target_category']}"
        available=sorted(diagnostics.glob("frame_*.npz"))
        samples=[]
        valid_detections=[i for i,p in enumerate(predictions[:len(available)]) if p.get("detection_count",0)>0
                          and p.get("target_state",{}).get("last_seen_age_s",1.)==0.]
        evidence=max(valid_detections,key=lambda i:predictions[i]["target_state"]["score"]) if valid_detections else len(available)//2
        selected=[0,evidence,len(available)-1]
        if v4:
            first_plan=next((i for i,p in enumerate(predictions[:len(available)]) if p.get("controller_state",{}).get("plan_id",0)>0),None)
            if first_plan is not None:selected.append(first_plan)
        for index in sorted(set(selected)) if available else []:
            values=np.load(available[index],allow_pickle=False)
            rgb_path=folder/"rgb"/f"frame_{index:06d}.png"
            if not rgb_path.exists():continue
            rgb=np.array(Image.open(rgb_path));mask=values["mask"]
            rgb[mask]=(.45*rgb[mask]+.55*np.array([240,65,90])).astype(np.uint8)
            fig,axes=plt.subplots(2,2,figsize=(12,9))
            axes[0,0].imshow(rgb);axes[0,0].axis("off")
            uv=predictions[index].get('target_state',{}).get('segmentation_centroid_uv')
            if uv is not None and mask.any():axes[0,0].scatter(*uv,marker='+',c='lime',s=70)
            axes[0,0].set_title(f"Actual RGB + current SAM3.1 mask / {index/10:.1f}s")
            depth=axes[0,1].imshow(values["depth_m"],vmin=.15,vmax=5.,cmap="magma_r")
            axes[0,1].axis("off");axes[0,1].set_title("RGB-predicted metric depth (m)")
            fig.colorbar(depth,ax=axes[0,1],fraction=.04)
            known,occupied=values["known"],values["occupied"]
            origin,res=values["origin"],float(values["resolution"])
            extent=[origin[0],origin[0]+known.shape[0]*res,origin[1],origin[1]+known.shape[1]*res]
            image=np.full((*known.shape,3),.35);image[known]=.92;image[occupied]=[.8,.15,.12]
            axes[1,0].imshow(image.transpose(1,0,2),origin="lower",extent=extent)
            semantic=np.ma.masked_where(values["semantic_confidence"]<=0,values["semantic_value"])
            heat=axes[1,1].imshow(semantic.T,origin="lower",extent=extent,cmap="viridis",vmin=.1,vmax=.35)
            axes[1,1].set_facecolor(".35")
            fig.colorbar(heat,ax=axes[1,1],fraction=.04)
            pose=values["map_from_base"];path=values["path_xy"]
            for ax in axes[1]:
                ax.scatter(*pose[:2,3],c="dodgerblue",s=20,zorder=5)
                ax.arrow(*pose[:2,3],*(pose[:2,0]*.3),color="dodgerblue",width=.02,zorder=5)
                if len(path):ax.plot(path[:,0],path[:,1],color="orange",linewidth=2)
                if v4:
                    from matplotlib.patches import Polygon
                    a,b,c,d=manifest["adapter_config"]["robot"]["footprint_xy_m"]
                    rotation=pose[:2,:2]
                    polygon=np.array([[a,b],[c,b],[c,d],[a,d]])@rotation.T+pose[:2,3]
                    ax.add_patch(Polygon(polygon,fill=False,edgecolor="dodgerblue",linewidth=1.2,zorder=6))
                    if v5:
                        margin=float(values["motion_margin_m"])
                        padded=np.array([[a-margin,b-margin],[c+margin,b-margin],[c+margin,d+margin],[a-margin,d+margin]])@rotation.T+pose[:2,3]
                        ax.add_patch(Polygon(padded,fill=False,edgecolor="dodgerblue",linewidth=.8,linestyle="--",zorder=6))
                        if "controller_preview" in values and len(values["controller_preview"]):
                            preview=values["controller_preview"];ax.plot(preview[:,0],preview[:,1],color="cyan",linewidth=2,zorder=6)
                        station=predictions[index].get('controller_state',{})
                        if station.get('waypoint_rotation_reserved') and station.get('waypoint_pose') is not None:
                            from matplotlib.patches import Circle
                            waypoint=station['waypoint_pose'];radius=station['waypoint_rotation_radius_m']
                            if station.get('waypoint_rotation_mode')=='target_sweep':
                                heading=station['waypoint_target_heading_rad'];angle=float(wrap(heading-waypoint[2]))
                                wiggle=manifest['adapter_config']['waypoints']['recheck_heading_reserve_rad']
                                m=margin+manifest['adapter_config']['waypoints']['stopping_reserve_m']
                                shape=np.array([[a-m,b-m],[c+m,b-m],[c+m,d+m],[a-m,d+m]])
                                for delta in np.linspace(min(0.,angle-wiggle),max(0.,angle+wiggle),8):
                                    heading_angle=waypoint[2]+delta;cs,sn=np.cos(heading_angle),np.sin(heading_angle)
                                    ax.add_patch(Polygon(shape@np.array([[cs,sn],[-sn,cs]])+waypoint[:2],fill=False,edgecolor='green',linewidth=.6,alpha=.5))
                            else:ax.add_patch(Circle(waypoint[:2],radius,fill=False,edgecolor='green',linestyle='--',linewidth=1.2))
                            ax.scatter(waypoint[0],waypoint[1],marker='x',c='green',s=40)
                    if "path_se2" in values:
                        se2=values["path_se2"]
                        for waypoint in se2[::max(1,len(se2)//8)]:
                            ax.arrow(*waypoint[:2],.12*np.cos(waypoint[2]),.12*np.sin(waypoint[2]),color="orange",width=.012)
                            cs,sn=np.cos(waypoint[2]),np.sin(waypoint[2])
                            shape=np.array([[a,b],[c,b],[c,d],[a,d]])@np.array([[cs,sn],[-sn,cs]])+waypoint[:2]
                            ax.add_patch(Polygon(shape,fill=False,edgecolor="orange",linewidth=.6,alpha=.5))
                    target=predictions[index].get("target_state",{}).get("center_xyz")
                    if target is not None:ax.scatter(target[0],target[1],marker="*",c="magenta",s=70,zorder=7)
                    fine=predictions[index].get('target_state',{}).get('fine_center_xyz')
                    if fine is not None:
                        ax.scatter(fine[0],fine[1],marker='+',c='red',s=80,zorder=8)
                        ax.plot([pose[0,3],fine[0]],[pose[1,3],fine[1]],color='red',linestyle=':',linewidth=.8)
                    front=predictions[index].get('target_state',{}).get('front_pose')
                    if front is not None:
                        fc=np.asarray(front['center_xy']);normal=np.asarray(front['normal_xy'])
                        axis=np.array([fc,fc+normal*1.6])
                        ax.plot(axis[:,0],axis[:,1],color='purple',linestyle='--',linewidth=1.5)
                        ax.scatter(*fc,color='purple',marker='D',s=30,zorder=9)
                        ax.arrow(*fc,*(normal*.35),color='purple',width=.012,zorder=9)
                        desired=fc+normal*manifest['adapter_config']['front_alignment']['preferred_standoff_m']
                        ax.scatter(*desired,color='purple',marker='x',s=65,zorder=9)
                cells=np.argwhere(known)
                lo=origin+cells.min(axis=0)*res-.35;hi=origin+(cells.max(axis=0)+1)*res+.35
                ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),xlabel="RGB VO x (m)",ylabel="RGB VO y (m)")
                ax.set_aspect("equal")
            axes[1,0].set_title("Persistent occupancy + planned path; gray unknown")
            axes[1,1].set_title("Online semantic cosine relevance (not probability)")
            fig.tight_layout();plot=root/"plots"/f"{key}_{version}_online_{index:06d}.png"
            fig.savefig(plot,dpi=115);plt.close(fig)
            samples.append(f'<img loading="lazy" alt="Actual online depth occupancy semantic map" src="{uri(plot)}">')
        fig,axes=plt.subplots(2,1,figsize=(12,5),sharex=True)
        axes[0].plot(commands[:,1],commands[:,4],label="requested");axes[0].plot(commands[:,1],commands[:,6],label="applied",alpha=.7)
        axes[1].plot(commands[:,1],commands[:,5]);axes[1].plot(commands[:,1],commands[:,7],alpha=.7)
        axes[0].set_ylabel("v (m/s)");axes[1].set_ylabel("w (rad/s)");axes[1].set_xlabel("simulation seconds")
        axes[0].legend();fig.tight_layout();control=root/"plots"/f"{key}_continuous_commands.png"
        fig.savefig(control,dpi=115);plt.close(fig)
        # Truth is read exclusively here after execution, never by the policy.
        pose_rows=[(o["time_s"],p["controller_state"]["pose_xy"],p["controller_state"]["pose_yaw"])
                   for o,p in zip(obs,predictions) if "pose_xy" in p.get("controller_state",{})]
        odometry_html="";vo_errors={}
        if pose_rows:
            t=np.array([r[0] for r in pose_rows]);estimated=np.array([r[1] for r in pose_rows])
            start_yaw=float(yaw(states[0,5:9]));c,s=np.cos(start_yaw),np.sin(start_yaw)
            actual_xy=np.column_stack([np.interp(t,states[:,1],states[:,axis]) for axis in (2,3)])
            actual_xy=(actual_xy-states[0,2:4])@np.array([[c,-s],[s,c]])
            actual_yaw=np.interp(t,states[:,1],np.unwrap(yaw(states[:,5:9])))-start_yaw
            xy_error=np.linalg.norm(estimated-actual_xy,axis=1)
            yaw_error=np.abs(wrap(np.array([r[2] for r in pose_rows])-actual_yaw))
            vo_errors={"vo_final_xy_error_m":float(xy_error[-1]),"vo_max_xy_error_m":float(xy_error.max()),
                       "vo_final_heading_error_rad":float(yaw_error[-1])}
            fig,axes=plt.subplots(1,2,figsize=(12,4))
            axes[0].plot(actual_xy[:,0],actual_xy[:,1],label="Post-hoc physical truth")
            axes[0].plot(estimated[:,0],estimated[:,1],label="Online RGB VO")
            axes[0].set(xlabel="Start-relative x (m)",ylabel="Start-relative y (m)");axes[0].legend();axes[0].axis("equal")
            axes[1].plot(t,xy_error,label="XY error (m)");axes[1].plot(t,yaw_error,label="Heading error (rad)")
            axes[1].set_xlabel("Simulation seconds");axes[1].legend();fig.tight_layout()
            vo_plot=root/"plots"/f"{key}_odometry_audit.png";fig.savefig(vo_plot,dpi=115);plt.close(fig)
            odometry_html=f'<img loading="lazy" alt="Post-hoc audit of online RGB odometry against physics" src="{uri(vo_plot)}">'
        center_html=''
        if version in ('v5.1','v5.2','v5.3'):
            t=np.array([o['time_s'] for o in obs]);c=[p.get('controller_state',{}) for p in predictions]
            series=lambda name:np.array([r.get(name) if r.get(name) is not None else np.nan for r in c])
            fig,axes=plt.subplots(3,1,figsize=(12,6),sharex=True)
            axes[0].plot(t,series('target_center_range_m'));axes[0].axhspan(.59,.90,color='green',alpha=.12)
            axes[0].set_ylabel('Center range (m)')
            axes[1].plot(t,series('target_center_bearing_error_rad'));axes[1].axhspan(-.07,.07,color='green',alpha=.12)
            axes[1].set_ylabel('Center bearing (rad)')
            axes[2].plot(t,series('segmentation_source_age_s'));axes[2].axhline(.6,color='red',linestyle='--')
            axes[2].set(ylabel='Source age (s)',xlabel='Simulation seconds')
            fig.suptitle('Online segmentation center docking diagnostics; no ground-truth inputs')
            fig.tight_layout();center_plot=root/'plots'/f'{key}_center_docking.png'
            fig.savefig(center_plot,dpi=115);plt.close(fig)
            center_html=f'<img loading="lazy" alt="Online segmentation center range bearing and source age" src="{uri(center_plot)}">'
        final_map=np.load(available[-1],allow_pickle=False) if available else None
        coverage=float(final_map["known"].sum()*float(final_map["resolution"])**2) if final_map else 0.
        net=float(np.linalg.norm(states[-1,2:4]-states[0,2:4]))
        confirmed=sum(bool(p.get("target_state",{}).get("confirmed")) for p in predictions)
        masks=sum(p.get("detection_count",0) for p in predictions)
        visibility=[int(o["target_pixels_oracle_320"]) for o in obs]
        scan=[p for p in predictions if p.get("controller_state",{}).get("phase")=="initial_scan"]
        maximum_bins=max((p.get("controller_state",{}).get("scan_heading_bins",0) for p in predictions),default=0)
        confirmed_during_scan=any(p.get("target_state",{}).get("confirmed") and
            not p.get("controller_state",{}).get("initial_scan_complete",False) for p in predictions)
        scan_end=next((p for p in predictions if p.get("controller_state",{}).get("initial_scan_complete")),None)
        expired_before_scan_end=bool(confirmed_during_scan and scan_end and not scan_end.get("target_state",{}).get("confirmed"))
        duration=float(result["duration_sim_s"])
        latency=[p["latency_wall_s"] for p in predictions if "latency_wall_s" in p]
        record={"id":key,"target_category":result["target_category"],"outcome":result["outcome"],
            "duration_sim_s":duration,"path_length_m":result["path_length_m"],"net_displacement_m":net,
            "position_error_m":result["position_error_m"],"heading_error_rad":result["heading_error_rad"],
            "obstacle_contacts":result["obstacle_contacts"],"obstacle_overlap_paths":result["obstacle_overlap_paths"],
            "forward_s":forward,"backward_s":backward,"observed_area_m2":coverage,"mask_detections":masks,
            "oracle_visible_frames":sum(p>=25 for p in visibility),"oracle_peak_target_pixels":max(visibility,default=0),
            "confirmed_target_frames":confirmed,"panorama_heading_bins_of_12":maximum_bins,
            "initial_scan_frames":len(scan),"target_confirmation_expired_before_scan_end":expired_before_scan_end,
            "policy_wall_latency_p50_s":float(np.median(latency)) if latency else None,
            "policy_wall_latency_p95_s":float(np.quantile(latency,.95)) if latency else None,
            "rollout_wall_seconds":result["wall_seconds"],
            "reason_frames":dict(reasons),**motion_statistics(states),**vo_errors}
        if v4:
            controllers=[p.get("controller_state",{}) for p in predictions]
            # The actuator can append latched-failure observations without a
            # new model/map frame. Match diagnostics to the last saved map.
            last_online=predictions[min(len(available),len(predictions))-1] if available else predictions[-1]
            last_controller=last_online.get('controller_state',{})
            last_target=last_online.get("target_state",{}).get("center_xyz")
            last_pose=last_online.get("controller_state",{}).get("pose_xy")
            estimated_range=(float(np.linalg.norm(np.asarray(last_target[:2])-last_pose))
                             if last_target is not None and last_pose is not None else None)
            landmark_centers=np.asarray([p["target_state"]["center_xyz"][:2] for p in predictions
                if p.get("target_state",{}).get("confirmed") and p["target_state"].get("center_xyz") is not None])
            landmark_shift=(float(np.linalg.norm(landmark_centers[-1]-landmark_centers[0]))
                            if len(landmark_centers) else None)
            footprint_checks={}
            if final_map is not None:
                from rgbnav.robust_map import RobustMap,FootprintChecker
                final_pose=final_map["map_from_base"]
                final_yaw=float(np.arctan2(final_pose[1,0],final_pose[0,0]))
                for label,budget in (("online_margin",float(final_map["pose_uncertainty_m"])),("base_margin_only",0.)):
                    config=json.loads(json.dumps(manifest["adapter_config"]))
                    if v5:
                        from rgbnav.curvature_map import CurvatureMap
                        if label=="base_margin_only":config["curvature"]["local_geometry_margin_m"]=0.
                        audit_grid=CurvatureMap(config)
                        for name in audit_grid.FIELDS:setattr(audit_grid,name,np.zeros(final_map["known"].shape,np.float32))
                        audit_grid.recent_evidence=final_map["recent_evidence"].copy()
                        audit_grid.evidence_time=final_map["evidence_time"].copy()
                        audit_grid.time=float(obs[min(len(available),len(obs))-1]["time_s"])
                    else:audit_grid=RobustMap(config)
                    audit_grid.origin=final_map["origin"].copy()
                    audit_grid.seen=final_map["known"].astype(np.float32)
                    audit_grid.log_odds=final_map["occupancy_log_odds"].copy()
                    audit_grid.uncertainty_m=budget
                    check=FootprintChecker(audit_grid)
                    feasible,why,risk=check.pose(final_pose[:2,3],final_yaw,"move")
                    footprint_checks[label]={"margin_m":check.margin,"feasible":bool(feasible),"reason":why,
                        "unknown_body_fraction":risk if why in ("checked_footprint","insufficient_visibility") else None}
            record.update(goal_memory_retained_after_scan=bool(scan_end and scan_end.get("target_state",{}).get("confirmed")),
                approach_frames=sum(c.get("phase")=="approach" for c in controllers),
                maximum_plan_id=max((c.get("plan_id",0) for c in controllers),default=0),
                last_effective_margin_m=float(final_map["motion_margin_m"]) if final_map else None,
                final_estimated_landmark_range_m=estimated_range,
                estimated_landmark_shift_since_confirmation_m=landmark_shift,
                final_online_map_footprint_audit=footprint_checks,
                footprint_audit_scope="Post-hoc check on RGB-derived map; base-margin ablation was never executed and does not prove physical safety",
                visual_approach_terminated=any(p.get("terminal",False) for p in predictions))
            if path_audit:
                checked=next((r for r in path_audit["episodes"] if r["case"]==key),{})
                record["planned_path_reproduction_audit"]=checked
            if v5:
                moving=np.abs(commands[:-1,6])>.005;turning=np.abs(commands[:-1,7])>.02
                record.update(curved_command_s=float(dt[moving&turning].sum()),
                    zero_command_s=float(dt[~moving&~turning].sum()),
                    mean_command_speed_while_moving_m_s=float((dt[moving]*np.abs(commands[:-1,6][moving])).sum()/max(dt[moving].sum(),1e-9)),
                    initial_scan_heading_bins_of_12=scan_end["controller_state"].get("scan_heading_bins") if scan_end else None,
                    scan_exit_reason=scan_end["controller_state"].get("scan_exit_reason") if scan_end else None,
                    docking_goal_refined=any(c.get("docking_goal_refined") for c in controllers),
                    background_results_consumed=sum(p.get("background_perception") is not None for p in predictions),
                    background_stale_results_dropped=sum(bool((p.get("background_perception") or {}).get("dropped_stale_result")) for p in predictions),
                    stage_frames=dict(Counter(c.get("stage","unknown") for c in controllers)))
                record.update(final_goal_role=last_controller.get('goal_role'),
                    final_controller_phase=last_controller.get('station_phase',last_controller.get('stage')),
                    final_model_reason=last_online.get('reason'),
                    final_center_range_m=last_controller.get('target_center_range_m'),
                    final_center_bearing_error_rad=last_controller.get('target_center_bearing_error_rad'),
                    final_segmentation_source_age_s=last_controller.get('segmentation_source_age_s'),
                    final_fine_center_xyz=last_online.get('target_state',{}).get('fine_center_xyz'),
                    goal_role_frames=dict(Counter(c.get('goal_role','legacy') for c in controllers)))
                if version in ('v5.2','v5.3'):
                    visited={c.get('station_id') for c in controllers if c.get('station_phase') in ('settle','align','observe','reacquire')}
                    checks={t for c in controllers for t in c.get('station_detection_times_s',[])}
                    accepted={t for c in controllers for t,n in zip(c.get('station_detection_times_s',[]),c.get('station_detection_counts',[])) if n}
                    record.update(observation_stations_visited=len(visited),station_rechecks=len(checks),accepted_station_rechecks=len(accepted),
                        station_phase_frames=dict(Counter(c.get('station_phase','unknown') for c in controllers)))
                    if key in station_analysis:
                        detail=station_analysis[key]
                        record.update(observation_stations_visited=detail['physically_distinct_station_locations_15cm'],
                            station_visits=detail['station_visits'],repeated_nearby_station_visits=detail['repeated_nearby_station_visits'],
                            station_rechecks=detail['station_rechecks'],accepted_station_rechecks=detail['accepted_station_rechecks'])
        records.append(record)
        failures=[]
        if record.get('repeated_nearby_station_visits',0)>1:
            failures.append(f"发生 {record['station_visits']} 次停靠，但以真实物理位置 15cm 聚类只有 {record['observation_stations_visited']} 处独立站位；多次重新检测没有形成有效位移推进。")
        if result["outcome"] in ("policy_error","policy_unavailable"):
            error=next((p.get("error",p.get("reason","")) for p in predictions if p.get("failure")),"")
            failures.append("策略服务发生工程错误，本条不能用于评价导航能力："+error)
        if result["outcome"]=="collision":
            if result["obstacle_contacts"]:
                failures.append("PhysX 记录了实际物理接触，按原协议判碰撞失败；估计深度地图和底盘扫掠检查未能保证安全。")
            else:
                failures.append("底盘几何重叠检查命中障碍，按原协议判碰撞失败；本条接触回调没有记录实际接触。障碍路径保留在指标中。")
        if result["outcome"]=="localization_lost":failures.append("RGB 里程计连续失效超过阈值，控制器主动停止，本次按定位失败计。")
        if result["outcome"]=="exploration_stalled":failures.append("连通前沿、转向观察或已知空间退让持续无法推进，触发探索停滞退出。")
        if result["outcome"]=="exploration_stalled" and reasons.get("observed_obstacle_in_sweep",0) and any(
            p.get("controller_state",{}).get("path_points",0)>1 for p in predictions):
            failures.append("中心路径存在，但矩形底盘的转向扫掠被障碍阻止：二维连通路径没有保证每个位置的转动可执行，规划与执行约束仍不一致。")
        if result["outcome"]=="timeout":failures.append("预算内未完成严格到达，按超时计。")
        if result["outcome"]=="navigation_stalled":failures.append("超过预设窗口未获得足够平移进展，停止本条；目标记忆与最近 SE(2) 规划原因保留在逐帧日志中。")
        if version=='v5.3' and result['outcome']=='navigation_stalled' and last_controller.get('station_phase')=='align':
            failures.append('本条在末次对正阶段触发了仅统计平移的进展看门狗；小于10cm的站位微调和转向进展未重置16s平移窗口，导致对正流程尚未完成便退出。')
        if version=='v5.3' and record.get('visual_approach_terminated'):
            center_error=record.get('final_center_bearing_error_rad')
            if center_error is not None:
                failures.append(f'在线分割中心方位误差为 {center_error:.3f}rad；这与相对参考终点的真实朝向误差是两种指标。通用目标中心站位、单目深度及RGB定位并未保证复现示范的精确停车位置，视觉条件达成不等于严格评分成功。')
        if v4 and not v5 and result["outcome"]=="navigation_stalled" and footprint_checks:
            full,base=footprint_checks["online_margin"],footprint_checks["base_margin_only"]
            if not full["feasible"] and base["feasible"]:
                failures.append(f"事后重建末帧地图：含不确定性预算的 {full['margin_m']:.3f}m 余量使当前足迹已与已观察障碍相交，而仅保留基础 {base['margin_m']:.3f}m 余量时静态足迹可行。因此所有从当前足迹出发的扫掠均被拒绝，出现保守停车死锁。基础余量检查只是未执行的地图消融，不能证明减小余量后物理安全。")
        if result["outcome"]=="target_not_reacquired":failures.append("已执行接近路线，但未能重新获得新鲜目标确认，没有将记忆中的目标直接当作到达证据。")
        if result["outcome"].startswith("stopped_"):failures.append("视觉接近终止没有满足原参考终点的严格位置/朝向/可见性评分；通用站位不能替代该评分。")
        if v5 and record.get("scan_exit_reason")=="confirmed_target_priority":
            failures.append(f"出发扫描在已确认目标且存在已知可站位候选时提前结束，覆盖 {record['initial_scan_heading_bins_of_12']}/12 个朝向区间；这是本版目标优先策略，不代表完成全环视。")
        elif maximum_bins<12:failures.append(f"环视累计仅覆盖 {maximum_bins}/12 个朝向区间，没有证明完整观察四周。")
        if not confirmed:failures.append("未形成稳定的 SAM3.1 三维目标确认，主要运行在几何/语义探索阶段。单凭未检出不能断定目标检测漏检。")
        if expired_before_scan_end:failures.append("环视中已确认目标，但环视结束时短时确认窗口已过期，规划重新探索，没有利用已发现目标的长期记忆。")
        margin=float(final_map["motion_margin_m"]) if v4 and final_map else manifest["adapter_config"]["robot"]["obstacle_margin_m"]
        if vo_errors.get("vo_final_xy_error_m",0.)>margin:
            failures.append(f"事后审计末端 RGB 里程计位置误差为 {vo_errors['vo_final_xy_error_m']:.3f}m，超过当时 {margin:.3f}m 障碍余量；地图中的可达不保证物理安全。该误差是风险证据，不能单独证明全部碰撞原因。")
        if not any(p>=25 for p in visibility):failures.append("事后评分显示目标从未达到可见像素阈值，主要问题在目标进入视野之前。")
        if backward>forward:failures.append("倒退时长超过前进，需结合近身占据误差和前沿连通性判断阻塞原因。")
        caption=(f"{result['outcome']} · {duration:.1f}s · 路程 {result['path_length_m']:.3f}m · 净位移 {net:.3f}m · "
                 f"前进 {forward:.1f}s / 倒退 {backward:.1f}s · 已观察 {coverage:.2f}m² · 目标检出 {masks} 次")
        table.append(f'<tr><td><a href="#{html.escape(key)}">{html.escape(key)}</a></td><td>{html.escape(result["target_category"])}</td><td>{html.escape(result["outcome"])}</td><td>{duration:.1f}</td><td>{result["path_length_m"]:.3f}</td><td>{net:.3f}</td><td>{coverage:.2f}</td></tr>')
        plots=''.join(f'<img loading="lazy" alt="Physical trace versus expert reference" src="{uri(path)}">' for path in sorted((root/"plots").glob(f"{key}.png")))
        behavior=(f'<p>环视后保留目标记忆：{"是" if record["goal_memory_retained_after_scan"] else "否"}；视觉接近终止请求：{"是" if record["visual_approach_terminated"] else "否"}；规划次数：{record["maximum_plan_id"]}。这些行为指标不替代严格成功评分。</p>' if v4 else "")
        if v5:
            behavior+=f'<p>曲线指令 {record["curved_command_s"]:.1f}s；零指令 {record["zero_command_s"]:.1f}s；移动时指令均速 {record["mean_command_speed_while_moving_m_s"]:.3f}m/s；靠近后站位细化：{"是" if record["docking_goal_refined"] else "否"}。</p>'
            if version in ('v5.2','v5.3'):behavior+=f'<p>停靠 {record.get("station_visits",record["observation_stations_visited"])} 次，真实独立站位 {record["observation_stations_visited"]} 处（15cm 聚类）；到点新检测 {record["station_rechecks"]} 次，其中目标关联接受 {record["accepted_station_rechecks"]} 次。绿色为预留转向空间，包含停车误差余量。</p>'
        cards.append(f'''<section id="{html.escape(key)}"><h2>{number}. {html.escape(key)} / {html.escape(result['target_category'])}</h2>
        <p>{html.escape(caption)}</p><p>严格终点位置误差 {result['position_error_m']:.3f}m，朝向误差 {result['heading_error_rad']:.3f}rad。</p>{behavior}<video controls playsinline preload="metadata" src="{uri(folder/'front_rgb.mp4','video/mp4')}"></video>
        <p>原始物理 RGB 视频，10 fps；世界真值轨迹仅在下方评测图使用。</p>
        <p><a download="{key}_trajectory.csv" href="{uri(folder/'trajectory.csv','text/csv')}">下载真实物理轨迹 CSV</a> ·
        <a download="{key}_aligned_comparison.csv" href="{uri(folder/'aligned_comparison.csv','text/csv')}">下载同初始化专家对照 CSV</a></p>{plots}
        <img loading="lazy" alt="Requested and applied continuous velocities" src="{uri(control)}">{odometry_html}{center_html}{''.join(samples)}
        <p>{' '.join(html.escape(s) for s in failures) if failures else '该次结果需按原始轨迹和严格评分解读。'}</p>
        <details><summary>实际控制原因计数及指标</summary><pre>{html.escape(json.dumps(record,ensure_ascii=False,indent=2))}</pre></details></section>''')
    write_json(root/"analysis.json",{"kind":"three_fixed_physical_validation_cases","metrics":records,
        "no_depth_sensor":True,"no_scene_map_for_control":True,"semantic_map":"actual online BLIP2 cosine relevance",
        "not_cross_scene_generalization_evidence":True})
    title="Our Method "+version+" · "+("曲线连续接近与近处视觉对正" if v5 else "矩形底盘 SE(2) 路径规划与长期目标记忆" if v4 else "连续控制与在线语义探索")
    development_note=""
    if (root/"development_history.json").exists():
        development_note=("<p>上一轮 v5 已完成相同三条物理验证，严格成绩为 0/3，三条均为 stopped_off_goal，完整评分及视频保留在 validation_v5_fixed。发现过渡点提前触发到达和近处追逐地面停车点的问题后，本轮修正中心精调及目标角色，在新目录重新固定同三条任务；前轮失败成绩保留，没有更换 case。</p>" if v5 else "<p>前轮因目标查询重复融合同一观测的软件问题停止，未提交物理评分；原始 RGB、在线推理和中断记录保留在 validation_v4。本页为修复后同样三条固定任务的新运行，没有更换 case。</p>" if v4 else
            "<p>此前一次工程诊断因目标确认状态的 JSON 类型错误中断，完整保存在 validation_v3；本页为修复后相同三条固定任务的新运行，没有更换 case。</p>")
    if (root/"engineering_abort.json").exists():
        development_note+="<p>本目录为主动中断的工程诊断，原始 RGB 和在线推理保留；物理状态未提交，不能用于成功率或实际轨迹评分。</p>"
    if version=='v5.2':development_note+='<p>用户进一步要求在旋转空间充足的途径点停靠、快速对准中心并重新检测。此前 v5.1 队列在水槽完整提交后停止：该条 61.9s、真实路程 1.661m、navigation_stalled、无碰撞；另外两条未执行。其单条报告和实际轮驱轨迹保留在 validation_v5_center_fixed。本页是新冻结的 v5.2 三条运行。</p>'
    if version=='v5.3':development_note+='<p>v5.2 在水槽/灶台两条完整提交后停止队列，冰箱未执行；原视频、评分和轨迹保留在 validation_v5_waypoint_fixed。水槽出现 14 次停靠但只有 1 处真实独立位置；事后地图中 0.8m 候选被完整 360° 旋转及停车余量全部排除。本版将预留空间改为实际目标转向扫掠，并排除近期无进展的重复站位；本页为新冻结的相同三条运行。</p>'
    method_note=("<p>v4 使用同一矩形足迹检查器进行 SE(2) 路径搜索和在线执行，路线由分开的原地转向、直行、倒退组成；有效路线持续保持，观测到阻塞或偏离后重规划。已确认目标长期保留，停车仍要求新鲜视觉确认。障碍余量包含基于运动累计的启发式不确定性预算，未被验证为概率置信界。</p><p>v4 另展示首次规划帧。地图中蓝色为估计底盘位姿与矩形足迹，橙色为规划路线、朝向与抽样足迹，紫色星号为记忆中的估计目标；这些均来自实际在线输出。</p>" if v4 else "")
    if v5:
        method_note='<p>v5 使用含圆弧原语的混合 SE(2) 搜索及本项目 NumPy MPPI 局部控制器，允许 v、ω 同时非零。中间路径点连续通过，速度仅在最终站位附近、急弯及障碍附近降低；靠近后根据最新目标/几何再细化一次站位，最后用有时间戳补偿的图像方位对正。该控制器不是 Nav2 插件。</p><p>目标确认且存在可站位候选后允许提前结束出发扫描。确认后的 SAM/BLIP 更新使用单个后台任务，几何与源时间戳随结果保存，过期结果丢弃；未把旧掩码叠到新 RGB。近处硬检查保留基础底盘余量加固定几何余量，累计 VO 漂移作为软避障代价；重复新鲜自由观测才能替换旧占据证据。这一余量策略变化仍需物理验证。</p><p>蓝色实线为估计矩形底盘，虚线为硬检查余量；橙色为全局圆弧路线，青色为本帧 MPPI 预测路线，紫色星号为估计目标。图片仅叠加与该帧时间匹配的掩码。</p>'
        if version=='v5.1':
            method_note=method_note.replace('再细化一次站位','在中心明显变化时细化站位')
            method_note+='<p>v5.1 明确分工：RGB 估计深度的占据图约束可达性、路线、速度与制动；BLIP2 语义相关性只为目标未确认时的前沿搜索排序。目标确认后不再由语义图选终点。SAM 掩码像素质心及中心邻域估计深度提供近处三维精调中心，多观测稳定且新鲜才可使用。过渡点禁止触发到达，精调站位还需检查目标距离与中心方位；最后以新鲜分割方位正对目标。近处小幅纵向误差采用有符号位置反馈，保留完整扫掠和制动检查。通用中心站位与数据集指定终点仍可能不一致。</p>'
        if version=='v5.2':
            method_note='<p>v5.2 按用户要求使用“旋转空间途径点”循环。RGB 估计深度障碍图约束可达性、曲线、速度及制动；语义相关性只引导目标未确认时的搜索，确认目标后不参与终点选择。SAM 分割像素质心及估计深度提供位置精调与中心朝向。</p><p>观察站位要求完整矩形底盘旋转一周的扫掠圆及额外 8cm 停车误差余量全部已知、无占据。约 0.7m 一段，窄通道内连续穿行，选到可旋转的位置才设停靠点。到点先制动，再以最高 0.7rad/s 对向目标中心；强制使用此后新捕获的 RGB 和对应位姿检测，丢弃旧后台结果，再更新地图并规划下一段。失视时在该站位内进行有界角度重观测。最终还需合理估计距离、两个不同时间的关联有效新检测和中心方位小于 0.07rad。</p><p>两站之间使用混合 SE(2) 圆弧搜索与本项目 NumPy MPPI 控制器，所有指令前缀及制动仍经过矩形扫掠检查。绿色虚线圆为计划旋转空间，橙色为路线，青色为局部预测，红色加号及虚线为有效分割深度中心，紫色星号为长期地标。初始建图环视仍使用逐段扫掠与原有限未知空间预算，并不假设已有完整安全旋转圆。所有地图均来自 RGB；可旋转地图证据不等于物理安全或跨场景保证，通用中心站位不保证与数据集指定终点相同。</p>'
        if version=='v5.3':
            method_note='<p>v5.3 使用途径点循环：深度障碍图决定可达性、曲线路径和转向空间；语义图只提供未确认目标时的搜索方向；SAM 分割中心与估计深度负责近处精调和最终中心朝向。两站之间沿曲线行驶，约 0.7m 一段；到点制动 0.5s，以最高 0.7rad/s 朝向目标中心，再用此后新捕获 RGB 与对应位姿检测、更新地图并规划下一段。</p><p>站位预留实际到达朝向至目标朝向的完整矩形扫掠，另含 0.08rad 重检测转向余量及 5cm 停车位置余量；所有相交网格均需已知、无占据。停车容差 4cm，到点按实际位姿再检查，必要重观测转向也单独复核。近期 30s 内、20cm 附近的已观察站位在尚未满足最终距离时被排除，避免原地重复检测。最终停车要求合理估计距离、两个不同时间的有效关联新检测和分割中心方位误差小于 0.07rad。两站间仍使用圆弧混合搜索与本项目 NumPy MPPI，指令和制动经过底盘扫掠检查。</p><p>绿色矩形组为预留目标转向扫掠，橙色为路径，青色为局部预测，红色为有效分割深度中心，紫色为长期地标。真值只用于事后评分与真实独立站位统计；地图约束不代表物理安全保证，中心站位也不保证与数据集精确终点相同。</p>'
        if manifest['adapter_config'].get('front_alignment',{}).get('enabled'):
            method_note='<p>v5.4 将目标正面中心和水平朝外法线共同建模。SAM 分割冰箱门板、微波炉门或水槽/灶台对应橱柜；RGB 估计深度拟合竖直正面，台盆/灶台水平面不能提供接近方向。重复静止帧不构成多视角证据，方向冲突、水平截断或新观测拟合失败时禁止到达。</p><p>可信正面确定后，最终候选限制在中轴线附近；侧面点仅供观察或过渡。途径点保留目标转向扫掠，沿曲线绕障，近处可倒车修正。到达同时要求估计横向偏差≤7cm、正面距离0.8±0.1m、正面朝向差≤0.10rad、中心方位差&lt;0.07rad，以及本站两个不同时间的新正面观测。上述均是在线估计，不能替代真实物理评分。</p><p>紫色虚线/箭头表示估计正面中轴线与朝外法线，紫色叉号为期望站位；绿色矩形为转向空间，橙色为路线，青色为局部预测。严格参考终点8cm/0.12rad评分未放宽。末端转向按角度进展计时，避免仅因未平移被提前中断。</p>'
    previous_version="v4" if v5 else "v3"
    previous=root.parent/f"validation_{previous_version}_fixed/analysis.json"
    comparison=""
    if v4 and previous.exists():
        old={r["id"]:r for r in read_json(previous)["metrics"]}
        rows=[]
        for new in records:
            prior=old[new["id"]]
            rows.append(f'<tr><td>{html.escape(new["target_category"])}</td><td>{prior["outcome"]}</td><td>{new["outcome"]}</td><td>{prior["duration_sim_s"]:.1f} / {new["duration_sim_s"]:.1f}</td><td>{prior["path_length_m"]:.3f} / {new["path_length_m"]:.3f}</td><td>{prior["stationary_rotation_s"]:.1f} / {new["stationary_rotation_s"]:.1f}</td></tr>')
        comparison=f'<h2>同初始化历史对照</h2><p>同一验证任务被用于开发比较，不能作为独立测试集或跨环境泛化结论。严格评分及速度上限保持一致，碰撞检查仍启用；v5 允许曲线，控制协议与 v4 的互斥速度协议不同。</p><div class="table"><table><tr><th>目标</th><th>{previous_version} 结果</th><th>{version} 结果</th><th>仿真秒</th><th>路程 m</th><th>原地转动 s</th></tr>'+''.join(rows)+'</table></div>'
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>'''+title+'''</title><style>body{font-family:system-ui,sans-serif;max-width:1120px;margin:32px auto;padding:0 20px;color:#202631;line-height:1.65;background:#f5f7fa}section{background:white;padding:24px;margin:28px 0;border-radius:12px}video,img{display:block;width:100%;max-width:100%;margin:14px 0;border-radius:7px}video{max-height:640px;background:#111}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}table{border-collapse:collapse;width:100%;white-space:nowrap}td,th{text-align:left;padding:8px;border-bottom:1px solid #ddd}.table{overflow-x:auto}h1,h2,p{overflow-wrap:anywhere}</style>
    <h1>'''+title+'''</h1><p>预训练 DepthPro + RGB 里程计、持续占据图、BLIP2 语义相关性图、连通前沿搜索、SAM3.1 三维目标确认与通用接近站位。
    使用连续目标角度/位置误差生成 v、ω，'''+('允许前进和转向组合成曲线' if v5 else '转向和平移互斥')+'''，不依赖六动作 token、厨房坐标、预知场景地图或训练终点距离。</p>
    <p>本目录列出的固定验证任务使用原始完整物理初始化；每条最多 120 秒仿真时间，包含出发环视，无自动重试。
    新速度上限 0.25 m/s、0.7 rad/s，与旧固定速度协议不同。原严格评分保留：参考终点误差 ≤8cm、朝向 ≤0.12rad、目标可见、停止稳定且无碰撞。
    目标类别之外的世界真值仅用于评分；控制端不接收传感器深度、全局真值位姿或参考目标坐标。</p>
    <p>灰色是未知区域。环视允许有限未知比例的转动，并检查已观察障碍物；此策略有观察风险，不能保证未知空间绝对安全。
    语义热力图是在线图文余弦相关性，不是校准后的目标概率。这里只评测一个厨房，不能据此宣称跨环境泛化。</p>
    <p>10 Hz 是仿真观测时钟，模型推理和物理渲染按墙钟串行运行，未证明真机 10 Hz 实时吞吐。每条日志保留实际推理延迟。</p>
    <p>在线样本固定选取首帧、可同帧叠加的目标检测最高分帧（没有则取中间帧）及最后推理帧；v4/v5 增加首次规划帧，重复帧只展示一次。掩码只显示该帧实际输出。</p>
    '''+method_note+development_note+comparison+'''<div class="table"><table><tr><th>Case</th><th>目标</th><th>结果</th><th>仿真秒</th><th>路程 m</th><th>净位移 m</th><th>观察 m²</th></tr>'''+''.join(table)+'''</table></div>
    <p>严格成功：'''+str(sum(r["outcome"]=="success" for r in records))+"/"+str(len(records))+'''。以下视频、图片全部内嵌，来自本次真实在线推理与物理闭环记录。</p>'''+''.join(cards)+"</html>"
    (root/"index.html").write_text(page)
    print(json.dumps({"html":str(root/"index.html"),"episodes":len(records),"embedded_media":True}))


if __name__=="__main__":main()
