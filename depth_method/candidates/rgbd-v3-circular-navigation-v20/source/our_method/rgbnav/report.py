"""Export committed actual trajectories, overlays, metrics and RGB videos."""

import argparse
import csv
from pathlib import Path
import shutil
import subprocess
import numpy as np
from .evaluation import summarize,read_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation",type=Path,required=True)
    parser.add_argument("--videos",action="store_true")
    parser.add_argument("--overwrite-videos",action="store_true")
    args=parser.parse_args()
    summary=summarize(args.evaluation); manifest=read_json(args.evaluation/"manifest.json")
    columns=("id","target_category","outcome","duration_sim_s","position_error_m","heading_error_rad","spl","common_time_ade_m","reference_time_coverage")
    with (args.evaluation/"per_episode_metrics.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=columns,extrasaction="ignore");writer.writeheader();writer.writerows(summary["results"])
    if not summary["results"]: return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plots=args.evaluation/"plots";plots.mkdir(exist_ok=True)
    for result in summary["results"]:
        case=next(c for c in manifest["cases"] if c["id"]==result["id"])
        reference=np.load(case["reference_trajectory"],allow_pickle=False)["states"]
        folder=args.evaluation/"episodes"/case["id"]
        actual=np.load(folder/"trajectory.npz",allow_pickle=False)["states"]
        figure,axis=plt.subplots(figsize=(7,6))
        axis.plot(reference[:,2],reference[:,3],label="Expert physical reference")
        axis.plot(actual[:,2],actual[:,3],label="Our method physical rollout")
        axis.scatter(*actual[0,2:4],marker="o",label="Identical initial state")
        axis.scatter(*case["task"]["target"]["goal_xy"],marker="*",label="Scoring goal")
        axis.set(xlabel="World x (m)",ylabel="World y (m)",title=case["id"]+" / "+result["outcome"])
        points=np.vstack((reference[:,2:4],actual[:,2:4],np.asarray(case["task"]["target"]["goal_xy"])))
        lo,hi=points.min(0),points.max(0);center=(lo+hi)/2;span=max(float(np.max(hi-lo))*1.2,.5)
        axis.set_xlim(center[0]-span/2,center[0]+span/2);axis.set_ylim(center[1]-span/2,center[1]+span/2)
        axis.set_aspect("equal");axis.grid(alpha=.2)
        axis.legend(loc="upper center",bbox_to_anchor=(.5,-.13),ncol=2,fontsize=8,frameon=False)
        figure.subplots_adjust(left=.13,right=.96,top=.93,bottom=.23)
        figure.savefig(plots/(case["id"]+".png"),dpi=150);figure.savefig(plots/(case["id"]+".svg"));plt.close(figure)
        if args.videos:
            if (folder/"front_rgb.mp4").is_file() and not args.overwrite_videos: continue
            ffmpeg=shutil.which("ffmpeg")
            if ffmpeg is None:
                import imageio_ffmpeg
                ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
            subprocess.run([ffmpeg,"-hide_banner","-loglevel","error","-y","-framerate","10","-i",str(folder/"rgb/frame_%06d.png"),
                "-frames:v",str(result["frames"]),"-an","-vf","scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p",
                "-c:v","libx264","-profile:v","high","-level:v","3.1","-crf","16","-g","16","-keyint_min","16",
                "-sc_threshold","0","-bf","0","-color_primaries","bt709","-color_trc","bt709","-colorspace","bt709",
                "-color_range","tv","-video_track_timescale","10000",str(folder/"front_rgb.mp4")],check=True)


if __name__=="__main__": main()
