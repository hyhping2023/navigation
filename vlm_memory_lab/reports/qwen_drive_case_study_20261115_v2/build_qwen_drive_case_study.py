"""Render measured Qwen-Drive results as a single portable, offline case-study HTML."""
import argparse, base64, hashlib, io, json, shutil, subprocess
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image

LAB=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    run=a.run_dir.resolve();out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=False)
    protocol=read(run/'protocol.json');ev=read(run/'evaluation.json');responses=read(run/'responses.json')
    images={};meta={}
    for f in sorted((run/'images').iterdir()):
        im=Image.open(f).convert('RGB');im.thumbnail((800,800),Image.Resampling.LANCZOS)
        b=io.BytesIO();im.save(b,format='JPEG',quality=82,optimize=True)
        images[f.name]='data:image/jpeg;base64,'+base64.b64encode(b.getvalue()).decode()
        meta[f.name]={'source_sha256':sha(f),'derivative_size':list(im.size),'bytes':len(b.getvalue())}
    # Historical scene context only. Qwen-Drive did not control this trajectory.
    sampling=read(run/'sampling.json');rgb=LAB.parent/Path(sampling['rows'][0]['source_path']).parent
    frames=sorted(rgb.glob('*.png'));indices=list(range(0,len(frames),10))
    if indices[-1]!=len(frames)-1:indices.append(len(frames)-1)
    stream=io.BytesIO()
    for i in indices:
        im=Image.open(frames[i]).convert('RGB').resize((480,270),Image.Resampling.LANCZOS)
        im.save(stream,format='JPEG',quality=75)
    ffmpeg=Path.home()/'.cache/ms-playwright/ffmpeg-1010/ffmpeg-linux'
    video=out/'historical_context_480x270_1fps.webm'
    cmd=[str(ffmpeg),'-v','error','-f','image2pipe','-framerate','1','-c:v','mjpeg','-i','pipe:0','-an','-c:v','libvpx','-b:v','100k','-crf','38','-deadline','good','-cpu-used','4','-threads','2','-pix_fmt','yuv420p',str(video)]
    r=subprocess.run(cmd,input=stream.getvalue(),capture_output=True);(out/'encode.log').write_bytes(r.stdout+r.stderr)
    if r.returncode:raise RuntimeError(r.stderr.decode())
    vm={'source':'Retained rgbd-v4 dev-v16 kitchen20_12 trajectory; not Qwen-Drive control',
        'source_frames':len(frames),'output_frames':len(indices),'selected_indices':indices,'fps':1,'size':[480,270],
        'duration_s':len(indices),'bytes':video.stat().st_size,'sha256':sha(video),
        'note':'Historical overview at 1 fps; final source frame explicitly included. Presentation duration is rounded, not exact simulation timing.'}
    old=read(run/'historical_comparison.json')
    data={'evaluation':ev,'protocol':protocol,'responses':responses,'sampling':sampling,'images':images,
          'historical_models':old['models'],'planner':read(run/'road_planner_control.json'),
          'compatibility':read(run/'classroom_planner_compatibility.json'),
          'audit':read(run/'independent_audit.json'),'video_meta':vm,
          'video':'data:video/webm;base64,'+base64.b64encode(video.read_bytes()).decode()}
    template=Path(__file__).with_name('qwen_drive_case_study.template.html')
    payload=json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
    dest=out/'Qwen-Drive_教室场景_Case_Study.html';dest.write_text(template.read_text().replace('__DATA__',payload))
    receipt={'created_utc':datetime.now(timezone.utc).isoformat(),'report_sha256':sha(dest),'report_bytes':dest.stat().st_size,
        'source_run':run.name,'video':vm,'images':meta,'new_model_calls':0,'new_simulation_steps':0,
        'source_bindings':{n:sha(run/n) for n in ['protocol.json','responses.json','evaluation.json','independent_audit.json','classroom_planner_compatibility.json','road_planner_control.json']}}
    (out/'build_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    shutil.copy2(__file__,out/Path(__file__).name);shutil.copy2(template,out/template.name)
    print(json.dumps({'html':str(dest),'bytes':dest.stat().st_size,'video_bytes':vm['bytes']},ensure_ascii=False))

if __name__=='__main__':main()
