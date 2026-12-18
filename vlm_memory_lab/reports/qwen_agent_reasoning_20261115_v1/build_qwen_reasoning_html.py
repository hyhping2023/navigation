"""Build a single offline HTML from frozen logs; no model/simulator calls."""
import argparse
import base64
from datetime import datetime, timezone
import hashlib
import html
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image

LAB=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(LAB/'src'))
from vlm_memory_lab.control.qwen_client import prepare_image


def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def esc(value):return html.escape(str(value))
def pretty(value):return json.dumps(value,ensure_ascii=False,indent=2)


def local(name):
    return LAB.parent/name.removeprefix('/workspace/navigation/') if name.startswith('/workspace/navigation/') else Path(name)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();source=a.source_dir.resolve();out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=False)
    native=source/'native_attempt3';runtime=read(native/'runtime.json');audit=read(native/'independent_audit.json')
    agent_audit=read(source/'agent_audit.json');replay=read(source/'space_replay/space_evidence.json')
    near=read(source/'self_occlusion_diagnosis.json');preflight=read(source/'preflight/preflight.json')
    receipt=read(source/'delivery_receipt.json')
    mismatches=[n for n,h in receipt['artifact_sha256'].items() if sha(source/n)!=h]
    if mismatches:raise RuntimeError({'old_evidence_changed':mismatches})
    # 23 samples at 5 fps preserve 4.6 s duration. The final exposure is kept.
    selected=list(range(0,46,2));selected[-1]=45
    video_meta={'source_frames':46,'source_size':[640,360],'source_fps':10,'selected_frame_indices':selected,
        'selected_sim_times_s':[runtime['captures'][i]['time_s'] for i in selected],
        'output_size':[480,270],'output_fps':5,'output_frames':len(selected),'duration_s':len(selected)/5,
        'codec':'VP8','container':'WebM','bitrate_limit':'180k','crf':34,'audio':False,
        'timestamp_note':'All retained frames have equal 0.2 s display duration; source simulation timestamps are retained separately. Final source frame is explicitly included. This is a compressed visual overview, not exact evidence for frame timing.'}
    (out/'video_protocol.json').write_text(pretty(video_meta)+'\n')
    ffmpeg=Path.home()/'.cache/ms-playwright/ffmpeg-1010/ffmpeg-linux'
    stream=io.BytesIO()
    for i in selected:
        frame=Image.open(source/'episode_frames'/f'{i:03d}.png').convert('RGB')
        frame.resize((480,270),Image.Resampling.LANCZOS).save(stream,format='JPEG',quality=84,subsampling=2)
    command=[str(ffmpeg),'-v','error','-f','image2pipe','-framerate','5','-c:v','mjpeg','-i','pipe:0',
        '-an','-c:v','libvpx','-b:v','180k','-crf','34','-deadline','good','-cpu-used','4','-threads','2',
        '-pix_fmt','yuv420p',str(out/'episode_480p5.webm')]
    encoded=subprocess.run(command,input=stream.getvalue(),capture_output=True)
    (out/'encode.log').write_bytes(encoded.stdout+encoded.stderr)
    if encoded.returncode:raise RuntimeError(encoded.stderr.decode())
    video_meta.update(bytes=(out/'episode_480p5.webm').stat().st_size,sha256=sha(out/'episode_480p5.webm'),command=command)

    images={};image_meta={}
    def asset(name,image,maximum_width=900,quality=87):
        if name in images:return name
        if isinstance(image,(str,Path)):im=Image.open(image).convert('RGB')
        else:im=Image.open(io.BytesIO(image)).convert('RGB')
        if im.width>maximum_width:im.resize((maximum_width,round(im.height*maximum_width/im.width)),Image.Resampling.LANCZOS)
        # thumbnail maintains aspect ratio and never enlarges evidence images.
        im.thumbnail((maximum_width,maximum_width*3),Image.Resampling.LANCZOS)
        buffer=io.BytesIO();im.save(buffer,format='JPEG',quality=quality,subsampling=0,optimize=True)
        images[name]='data:image/jpeg;base64,'+base64.b64encode(buffer.getvalue()).decode()
        image_meta[name]={'output_size':list(im.size),'bytes':len(buffer.getvalue()),'derivative_only':True}
        return name
    bindings=[]
    def model_image(name,response):
        paths=[local(x['path']) for x in response['image_layout']['sources']]
        raw,layout=prepare_image(paths)
        if hashlib.sha256(raw).hexdigest()!=response['image_sha256']:raise RuntimeError('Actual model-image reconstruction mismatch')
        bindings.append({'request_id':response['request_id'],'original_API_image_sha256':response['image_sha256'],'matched':True})
        return asset(name,raw,900,90)
    ground=runtime['current_view_grounding'];identity=ground['target_identity'];selection=ground['candidate_selection']
    model_image('identity_input',identity['response']);model_image('candidate_input',selection['response'])
    asset('target_box',source/'figures/raw_target_identity.png',900,90)
    # Keep the existing scientific figure as original PNG for legible axes/text.
    images['scientific_summary']='data:image/png;base64,'+base64.b64encode((source/'figures/agent_loop.png').read_bytes()).decode()
    asset('video_poster',source/'episode_frames/000.png',640,85)
    turn_data=[]
    explanations=[
        '当前前沿约 0.724 m，仍远于 0.20～0.30 m 距离带；朝向误差很小，四方向都有几何支持。模型选择短段前进。',
        '第一次运动停稳后重新观测：前沿约 0.721 m，仍未进入距离带，前进证据仍成立。模型基于这次新观测再次发出前进请求。',
        '目标仍可测、定位仍一致，但前进及左右转的体积证据不足。后退仍可选，模型本轮选择停止。未执行额外运动，也未声明到位。']
    capture_by_id={c['depth_frame'][0]:c for c in runtime['captures']}
    for i,t in enumerate(runtime['decision_probe']['turns']):
        model_image(f'turn_{i}_actual_input',t['response'])
        src,commit=t['commit']['source_frame_id'],t['commit']['commit_frame_id']
        asset(f'turn_{i}_source',native/f'rgb_frame_{src:04d}.png',900,90)
        asset(f'turn_{i}_commit',native/f'rgb_frame_{commit:04d}.png',900,90)
        segment=next((s for s in runtime['segments'] if s['name']==t.get('feedback',{}).get('request_id')),None)
        turn_data.append({'index':i,'title':['第一次前进','第二次前进','空间证据不足，停止'][i],
            'summary_cn':explanations[i],'record':t,'segment':segment,'source_time_s':capture_by_id[src]['time_s'],
            'commit_time_s':capture_by_id[commit]['time_s'],'target_evaluation':audit['target_evaluation_only'][i],
            'space_replay':replay['rows'][i]})
    # Separate sensory depth evidence: actual current raw depth, no fabricated scene.
    depth=np.load(native/'rgbd_00540.npz')['depth_optical_z_m']
    low,high=.25,1.2;normalized=np.clip((depth-low)/(high-low),0,1)
    color=np.stack((255*(1-normalized),180*np.sqrt(normalized),255*normalized),axis=-1)
    color[~np.isfinite(depth)]=[0,0,0]
    buffer=io.BytesIO();Image.fromarray(color.astype('uint8')).save(buffer,format='PNG')
    asset('depth_current',buffer.getvalue(),600,95)
    provenance={
        'created_utc':datetime.now(timezone.utc).isoformat(),'source_run':source.name,'source_receipt_sha256':sha(source/'delivery_receipt.json'),
        'source_evidence_unchanged':not mismatches,'evidence_binding_count':len(bindings),'bindings':bindings,
        'presentation_only':True,'new_model_calls':0,'new_physics_steps':0,'new_navigation_runs':0,'new_training_runs':0,
        'reasoning_scope':'Actual saved inputs, explicit model responses and reasons, deterministic revalidation, actuation and post-run analysis. No unsaved internal chain of thought is reconstructed.',
        'video':video_meta,'images':image_meta,
        'snapshot_sha256':{name:sha(source/name) for name in ['native_attempt3/runtime.json','native_attempt3/independent_audit.json','agent_audit.json','preflight/preflight.json','space_replay/space_evidence.json','self_occlusion_diagnosis.json']}}
    logs={'scope':provenance['reasoning_scope'],'runtime':runtime,'preflight':preflight,'execution_audit':audit,'agent_audit_checks':agent_audit['checks'],
        'space_replay':replay,'self_occlusion_diagnosis':near,'failures':{n:read(source/n) for n in ['initialization_failure.json','renderer_initialization_failure.json','runtime_derivation.json','render_failure_attempt1.json']},'presentation':provenance}
    data={'images':images,'identity':identity,'selection':selection,'turns':turn_data,'preflight':preflight,'audit':audit,'agent_audit':agent_audit,
        'replay':replay,'near':near,'video_meta':video_meta,'provenance':provenance,'logs':logs,
        'video_uri':'data:video/webm;base64,'+base64.b64encode((out/'episode_480p5.webm').read_bytes()).decode()}
    template=Path(__file__).with_name('qwen_reasoning_report.template.html').read_text()
    payload=json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
    if template.count('__REPORT_DATA__')!=1:raise RuntimeError('Template data marker mismatch')
    document=template.replace('__REPORT_DATA__',payload)
    dest=out/'Qwen27B_推理与执行报告.html';dest.write_text(document)
    provenance.update(html_bytes=dest.stat().st_size,html_sha256=sha(dest),source_generator_sha256=sha(Path(__file__)),template_sha256=sha(Path(__file__).with_name('qwen_reasoning_report.template.html')))
    (out/'build_receipt.json').write_text(pretty(provenance)+'\n')
    shutil.copy2(__file__,out/Path(__file__).name);shutil.copy2(Path(__file__).with_name('qwen_reasoning_report.template.html'),out/'qwen_reasoning_report.template.html')
    print(pretty({'html':str(dest),'html_bytes':dest.stat().st_size,'video_bytes':video_meta['bytes'],'video_frames':video_meta['output_frames'],'model_image_bindings':len(bindings),'old_evidence_unchanged':True}))


if __name__=='__main__':main()
