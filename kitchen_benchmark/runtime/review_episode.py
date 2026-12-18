"""Export three recorded public views from an episode for human review."""
import argparse
import base64
import gzip
from io import BytesIO
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def review(folder, output):
    receipt=json.loads((folder/"receipt.json").read_text())
    with gzip.open(folder/"private/policy-io.jsonl.gz","rt") as stream:
        recorded=[json.loads(line)["observation"] for line in stream]
    candidates=[0,len(recorded)//2,len(recorded)-1]
    if not recorded: raise ValueError("No recorded policy decisions")
    selected=[recorded[i] for i in dict.fromkeys(candidates)]
    frames=[Image.open(BytesIO(base64.b64decode(o["rgb_jpeg"]))).convert("RGB") for o in selected]
    width,height=frames[0].size
    sheet=Image.new("RGB",(width*len(frames),height+44),(248,248,248))
    label=ImageDraw.Draw(sheet)
    try: font=ImageFont.truetype("DejaVuSans.ttf",21)
    except OSError: font=ImageFont.load_default()
    for i,(o,img) in enumerate(zip(selected,frames)):
        sheet.paste(img,(i*width,0))
        label.text((i*width+14,height+8),f'{receipt["case"]}    {o["tick"]/60:.1f} s',
                   fill=(20,20,20),font=font)
    sheet.save(output,quality=92)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    review(args.folder,args.output)
