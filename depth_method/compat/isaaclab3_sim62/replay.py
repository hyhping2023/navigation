"""Replay the exact RTX case03 sensor/body trajectory on one GPU, sequentially."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import time
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[3]


def write(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value));tmp.replace(path)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gpu',type=int,default=0);a=p.parse_args();out=a.output.resolve()
    case=out/'runs/kitchen20_03';frames=[json.loads(s) for s in (case/'camera_states_eval_only.jsonl').read_text().splitlines()]
    frames=frames[::2]+([frames[-1]] if (len(frames)-1)%2 else [])
    dest=out/'fixed_replay';dest.mkdir(exist_ok=True)
    write(dest/'shared_trajectory.json',dict(source=str(case/'camera_states_eval_only.jsonl'),frames=frames,
        actual_navigation=False,policy_input=False,original_rgb_depth_intrinsics=True,original_body_poses=True))
    records=[]
    for backend in ['isaacsim_rtx','newton_warp','ovrtx']:
        folder=dest/backend;folder.mkdir(exist_ok=False);(folder/'rgb').mkdir()
        template=folder/'camera_template.json';write(template,frames[0])
        internal='/workspace/navigation/'+str(folder.relative_to(ROOT))
        cmd=['/home/ubuntu/envs/isaaclab3-sim6.2/bin/python',
            '/workspace/navigation/depth_method/compat/isaaclab3_sim62/renderer_service.py',
            '--output',internal,'--scene','/workspace/navigation/'+str((out/'scene_input.usda').relative_to(ROOT)),
            '--camera-template',internal+'/camera_template.json','--backend',backend,'--device','cuda:0',
            '--kit_args='+f'--/renderer/activeGpu={a.gpu} --/renderer/multiGpu/enabled=false --/plugins/carb.tasking.plugin/threadCount=16 --/plugins/omni.tbb.globalcontrol/maxThreadCount=16']
        command=['docker','exec','--user','ubuntu','-e',f'CUDA_VISIBLE_DEVICES={a.gpu}',
            '-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1','team-gpu7','bash','-c',
            'source /home/ubuntu/isaaclab3-sim62.env\nexec '+shlex.join(cmd)]
        began=time.monotonic();times=[];quality=[]
        with (folder/'service.log').open('w') as log:
            proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
            try:
                while not(folder/'ready.json').exists():
                    if proc.poll() is not None:raise RuntimeError(f'{backend} replay renderer failed')
                    if time.monotonic()-began>900:raise TimeoutError(f'{backend} cold startup >900s')
                    time.sleep(.05)
                for i,frame in enumerate(frames):
                    prefix=f'{i:06d}';write(folder/(prefix+'.request.json'),frame);t0=time.monotonic()
                    response=folder/(prefix+'.response.npz')
                    while not response.exists():
                        error=folder/(prefix+'.error.json')
                        if error.exists():raise RuntimeError(error.read_text())
                        if proc.poll() is not None:raise RuntimeError(f'{backend} replay renderer exited')
                        if time.monotonic()-t0>120:raise TimeoutError(f'{backend} capture timeout')
                        time.sleep(.001)
                    with np.load(response) as result:
                        image=result['rgb'].copy();z=result['depth'].copy();times.append(float(result['render_wall_s']))
                    Image.fromarray(image).save(folder/'rgb'/f'{i:06d}.png')
                    if backend=='isaacsim_rtx' or i%10==0 or i==len(frames)-1:np.save(folder/f'depth_{i:06d}.npy',z)
                    if backend!='isaacsim_rtx':
                        reference=np.asarray(Image.open(dest/'isaacsim_rtx/rgb'/f'{i:06d}.png')).astype(float)
                        mse=float(((image.astype(float)-reference)**2).mean())
                        reference_z=np.load(dest/'isaacsim_rtx'/f'depth_{i:06d}.npy')
                        overlap=np.isfinite(z)&np.isfinite(reference_z)&(z>=.25)&(z<=2.88)&(reference_z>=.25)&(reference_z<=2.88)
                        difference=abs(z[overlap]-reference_z[overlap])
                        quality.append(dict(frame=i,time_s=frame['time_s'],mae=float(abs(image-reference).mean()),
                            psnr_db=float(10*np.log10(255**2/max(mse,1e-9))),depth_overlap_pixels=int(overlap.sum()),
                            depth_mae_m=float(np.mean(difference)) if difference.size else None,
                            depth_p95_absolute_error_m=float(np.percentile(difference,95)) if difference.size else None))
                    response.unlink();(folder/(prefix+'.request.json')).unlink()
                    if i%50==0:print(json.dumps(dict(backend=backend,frames=i+1,total=len(frames))),flush=True)
            finally:
                (folder/'STOP').touch()
                try:proc.wait(timeout=45)
                except subprocess.TimeoutExpired:proc.terminate();proc.wait(timeout=15)
        import imageio_ffmpeg
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-framerate','5',
            '-i',str(folder/'rgb/%06d.png'),'-vf','scale=640:360','-c:v','libvpx-vp9','-deadline','realtime',
            '-cpu-used','6','-threads','2','-crf','36','-b:v','0',str(dest/(backend+'_same_trajectory.webm'))],check=True)
        records.append(dict(backend=backend,gpu=a.gpu,frames=len(times),cold_start=json.loads((folder/'ready.json').read_text()),
            median_ms=float(np.median(times)*1000),p95_ms=float(np.percentile(times,95)*1000),
            rendering_total_s=sum(times),wall_s=time.monotonic()-began,quality_against_rtx=quality))
        write(dest/'summary.json',dict(shared_frames=len(frames),source_case='kitchen20_03',same_gpu=a.gpu,
            runs=records,reference='RTX image comparison only; no physical ground-truth image',
            navigation_executions=0,source_materials_unchanged=True))
    sample_indices=np.linspace(0,len(frames)-1,min(8,len(frames)),dtype=int)
    for i in sample_indices:
        sheet=Image.new('RGB',(1280*3,760),(15,22,30));draw=ImageDraw.Draw(sheet)
        for column,backend in enumerate(['newton_warp','ovrtx','isaacsim_rtx']):
            draw.text((column*1280+20,12),f'{backend} | t={frames[i]["time_s"]:.1f}s | identical camera / body poses',fill='white')
            sheet.paste(Image.open(dest/backend/'rgb'/f'{i:06d}.png'),(column*1280,40))
        sheet.save(dest/f'comparison_{i:06d}.png')
    print(json.dumps(dict(completed=True,frames=len(frames),backends=len(records))),flush=True)


if __name__=='__main__':main()
