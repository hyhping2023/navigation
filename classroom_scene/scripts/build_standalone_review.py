"""Embed review videos and stills so all 18 cases can be viewed from one HTML file."""
import argparse,base64,json,re
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve()
def uri(path,mime):return 'data:'+mime+';base64,'+base64.b64encode(path.read_bytes()).decode()
s=(out/'index.html').read_text();match=re.search(r'const DATA=(.*?);\nconst S=',s,re.S);data=json.loads(match.group(1))
for r in data['summary']['results']:
 r['video']=uri(out/r['video'],'video/mp4');r['poster']=uri(out/r['poster'],'image/jpeg');ep=out/r['episode'];r['task_download']=uri(ep/'task.json','application/json');r['result_download']=uri(ep/'result.json','application/json')
s=s[:match.start(1)]+json.dumps(data,ensure_ascii=False).replace('</','<\\/')+s[match.end(1):]
for name in ['classroom_v2.png','overview_v2.png']:
 s=s.replace(f'src="{name}"','src="'+uri(out/name,'image/png')+'"')
for name in ['manifest.json','summary.json','recording_validation.json','depth_metric_probe.json']:
 s=s.replace(f'href="{name}"',f'download="{name}" href="'+uri(out/name,'application/json')+'"')
s=s.replace("document.getElementById('raw').href=r.episode+'/task.json'","document.getElementById('raw').download=r.id+'_task.json';document.getElementById('raw').href=r.task_download").replace("document.getElementById('result').href=r.episode+'/result.json'","document.getElementById('result').download=r.id+'_result.json';document.getElementById('result').href=r.result_download")
s=s.replace('<h1>教室 RGB-D 导航案例 · 首批 18 例</h1>','<h1>教室 RGB-D 导航案例 · 首批 18 例</h1><p>此单文件已内嵌 18 段视频，可离线切换播放；逐帧 RGB-D 原始文件保留在录制目录。</p>')
(out/'review_standalone.html').write_text(s)
print(json.dumps({'file':str(out/'review_standalone.html'),'bytes':(out/'review_standalone.html').stat().st_size,'embedded_videos':len(data['summary']['results'])}))
