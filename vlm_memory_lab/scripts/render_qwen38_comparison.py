"""Plot the fixed saved-RGB comparison; neither inference nor model selection."""
import argparse
import json
from pathlib import Path
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from PIL import Image


def read(p):return json.loads(p.read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--run-dir",type=Path,required=True)
    a=p.parse_args();run=a.run_dir;out=run/"figures";out.mkdir(exist_ok=False)
    lab=Path(__file__).resolve().parents[1]
    d=read(run/"comparison.json");old=read(lab/"runs/m4_rgb_presence_20261115_v1/rgb_target_presence.json")
    legacy={r["case_id"]:r for r in old["rows"]}
    rows=[r for r in d["rows"] if r["group"]=="json_presence" and r["arm"]=="raw"]
    def box(ax,b,color,style="-"):
        x1,y1,x2,y2=b;ax.add_patch(Rectangle((x1*640,y1*360),(x2-x1)*640,(y2-y1)*360,
            fill=False,edgecolor=color,linestyle=style,linewidth=2))
    def label(value):
        v=value.get("visible") if isinstance(value,dict) else None
        return "present" if v is True else ("absent" if v is False else "unknown/invalid")
    fig,axes=plt.subplots(2,3,figsize=(16,7.3),layout="constrained")
    for ax,row in zip(axes.flat,rows):
        number=int(row["case_id"].split("_")[1]);ax.imshow(Image.open(run/f"view_{number:02d}.png"))
        before=legacy[row["case_id"]]
        if row["expected"]["visible"]:box(ax,row["expected"]["bbox_xyxy_normalized"],"lime")
        for value,color,style in [(before["parsed"],"#ff5656","--"),(row["parsed"] if row["schema_error"] is None else None,"#31b8ff","-")]:
            if value and value.get("visible") is True and isinstance(value.get("bbox_xyxy"),list):box(ax,value["bbox_xyxy"],color,style)
        score=lambda r: "n/a" if r["bbox_IoU"] is None else f"{r['bbox_IoU']:.3f}"
        ax.set_title(f"View {number}: {row['query']} (truth: {'present' if row['expected']['visible'] else 'absent'})\n"
            f"InternVL4B: {label(before['parsed'])}, IoU {score(before)}\n"
            f"Qwen27B raw: {label(row['parsed'])}, IoU {score(row)}"+
            (" (invalid coordinate scale)" if row["schema_error"] else ""),fontsize=11)
        ax.set(xlim=(0,640),ylim=(360,0));ax.set_axis_off()
    fig.suptitle("Same two saved RGBs and original English JSON questions\n"
                 "Native Qwen image processing vs historical InternVL single-tile processing; model/stack comparison, not a parameter-count ablation.",fontsize=13)
    fig.legend(handles=[Patch(facecolor="none",edgecolor="lime",label="Manual reference"),
        Patch(facecolor="none",edgecolor="#ff5656",label="InternVL3.5-4B (historical)"),
        Patch(facecolor="none",edgecolor="#31b8ff",label="Qwen3.8-27B-FP8 (raw)")],loc="outside lower center",ncol=3)
    fig.savefig(out/"recognition_comparison.png",dpi=160,bbox_inches="tight")
    fig.savefig(out/"recognition_comparison.pdf",bbox_inches="tight");plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(15,6.8),layout="constrained")
    positives=[r for r in rows if r["expected"]["visible"]]
    for axes_row,row in zip(axes,positives):
        padded=next(r for r in d["rows"] if r["group"]=="json_presence" and r["arm"]=="letterbox448" and r["case_id"]==row["case_id"])
        before=legacy[row["case_id"]];number=int(row["case_id"].split("_")[1])
        for ax,title,item,b in zip(axes_row,["InternVL3.5-4B historical","Qwen27B original RGB","Qwen27B padded RGB, unpadded box"],
                [before,row,padded],[before["parsed"].get("bbox_xyxy"),row["canonical_source_box"],padded["canonical_source_box"]]):
            ax.imshow(Image.open(run/f"view_{number:02d}.png"));box(ax,row["expected"]["bbox_xyxy_normalized"],"lime")
            if b:box(ax,b,"#31b8ff")
            score="n/a" if item["bbox_IoU"] is None else f"{item['bbox_IoU']:.3f}"
            ax.set_title(f"{title}\n{row['query']}; IoU={score}",fontsize=11);ax.set_axis_off();ax.set(xlim=(0,640),ylim=(360,0))
    fig.suptitle("Positive-object localization under fixed coordinate conventions\n"
                 "Manual board body/basin references retained. Partial/very thin targets; no best-convention selection.",fontsize=13)
    fig.savefig(out/"localization_input_comparison.png",dpi=160,bbox_inches="tight")
    fig.savefig(out/"localization_input_comparison.pdf",bbox_inches="tight");plt.close(fig)
    adapted=read(lab/"runs/qwen38_coordinates_20261115_v1/comparison.json")
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout="constrained")
    for axes_row,row in zip(axes,positives):
        after=next(x for x in adapted["rows"] if x["case_id"]==row["case_id"])
        before=legacy[row["case_id"]];number=int(row["case_id"].split("_")[1])
        for ax,title,item,b in zip(axes_row,["InternVL3.5-4B historical","Qwen27B separate 0..1000 interface check"],
                [before,after],[before["parsed"].get("bbox_xyxy"),after["normalized"]["bbox_xyxy"] if after["schema_error"] is None else None]):
            ax.imshow(Image.open(run/f"view_{number:02d}.png"));box(ax,row["expected"]["bbox_xyxy_normalized"],"lime")
            if b:box(ax,b,"#31b8ff")
            value="n/a" if item["bbox_IoU"] is None else f"{item['bbox_IoU']:.3f}"
            ax.set_title(f"{title}\n{row['query']}; IoU={value}",fontsize=11)
            ax.set_axis_off();ax.set(xlim=(0,640),ylim=(360,0))
    fig.suptitle("Separate interface adaptation: fixed divide-by-1000 conversion\n"
                 "Only coordinate instruction changed, after original failures. Original strict 0..1 scores remain 0/2.",fontsize=12)
    fig.savefig(out/"coordinate_interface_comparison.png",dpi=160,bbox_inches="tight")
    fig.savefig(out/"coordinate_interface_comparison.pdf",bbox_inches="tight");plt.close(fig)
    shutil.copy2(__file__,out/Path(__file__).name)
    print(json.dumps({"status":"rendered","path":str(out)}))


if __name__=="__main__":main()
