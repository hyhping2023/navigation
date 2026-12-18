"""Check the standalone report in actual Chromium, including embedded media."""
import argparse
import asyncio
import base64
from datetime import datetime,timezone
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import urllib.request

from PIL import Image
import websockets


class Structure(HTMLParser):
    def __init__(self):super().__init__();self.external=[];self.identifiers=[]
    def handle_starttag(self,tag,attrs):
        for k,v in attrs:
            if k in ['src','href'] and v and not v.startswith(('#','data:')):self.external.append(v)
            if k=='id':self.identifiers.append(v)


async def verify(report,out,port):
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/json') as r:page=next(x for x in json.load(r) if x['type']=='page')
    async with websockets.connect(page['webSocketDebuggerUrl'],max_size=15*1024*1024) as ws:
        number=0;network=[];exceptions=[]
        async def call(method,params=None):
            nonlocal number
            number+=1;n=number;await ws.send(json.dumps({'id':n,'method':method,'params':params or {}}))
            while True:
                item=json.loads(await ws.recv())
                if item.get('method')=='Network.requestWillBeSent':network.append(item['params']['request']['url'])
                if item.get('method')=='Runtime.exceptionThrown':exceptions.append(item['params']['exceptionDetails'])
                if item.get('id')==n:
                    if 'error' in item:raise RuntimeError(item)
                    return item.get('result',{})
        async def js(expression):
            r=await call('Runtime.evaluate',{'expression':expression,'returnByValue':True})
            if 'exceptionDetails' in r:raise RuntimeError(r)
            return r['result'].get('value')
        async def ready(expression,timeout=12):
            for _ in range(int(timeout/.1)):
                if await js(expression):return
                await asyncio.sleep(.1)
            diagnostic=await js("({reportReady:window.reportReady||false,readyState:document.readyState,brokenImages:[...document.images].filter(x=>!x.complete||!x.naturalWidth).map(x=>({key:x.dataset.img,src:x.src.slice(0,90)})),videoError:document.getElementById('episode-video').error?.message})")
            (out/'failure_diagnostic.json').write_text(json.dumps({'condition':expression,'page':diagnostic,'exceptions':exceptions},ensure_ascii=False,indent=2)+'\n')
            raise RuntimeError('Readiness timed out: '+expression)
        await call('Runtime.enable');await call('Page.enable');await call('Network.enable')
        await call('Emulation.setDeviceMetricsOverride',{'width':1440,'height':1000,'deviceScaleFactor':1,'mobile':False})
        await call('Page.navigate',{'url':report.as_uri()})
        await ready("window.reportReady===true && [...document.images].filter(x=>x.getAttribute('src')).every(x=>x.complete&&x.naturalWidth>0)")
        await ready("document.getElementById('episode-video').readyState>=2")
        video=await js("(()=>{const v=document.getElementById('episode-video');return {width:v.videoWidth,height:v.videoHeight,duration:v.duration,readyState:v.readyState,codecSupport:v.canPlayType('video/webm; codecs=vp8'),source:v.src.substring(0,23)}})()")
        assert video['width']==480 and video['height']==270 and abs(video['duration']-4.6)<.03,video
        await js("document.getElementById('replay-video').click()")
        await asyncio.sleep(.65)
        playback=await js("(()=>{const v=document.getElementById('episode-video');return {time:v.currentTime,paused:v.paused,frames:v.getVideoPlaybackQuality().totalVideoFrames}})()")
        assert playback['time']>.2 and not playback['paused'] and playback['frames']>=2,playback
        await js("document.getElementById('episode-video').pause();document.getElementById('episode-video').currentTime=4.2")
        await ready("Math.abs(document.getElementById('episode-video').currentTime-4.2)<.03 && !document.getElementById('episode-video').seeking")
        seek=await js("({time:document.getElementById('episode-video').currentTime,seeking:document.getElementById('episode-video').seeking})")
        await js("document.getElementById('speed-slow').click()")
        assert await js("document.getElementById('episode-video').playbackRate")==.5
        await js("document.getElementById('speed-normal').click()")
        tabs=[]
        for i,expected in enumerate(['第一次前进','第二次前进','空间证据不足，停止']):
            await js(f"document.getElementById('tab-{i}').click()")
            await ready("[...document.querySelectorAll('#decision-content img')].every(x=>x.complete&&x.naturalWidth>0)")
            result=await js("({title:document.querySelector('#decision-content h3').textContent,steps:document.querySelectorAll('#decision-content .step-title').length,selected:document.querySelector('.tabs [aria-selected=true]').id,hasRawReason:document.querySelector('#decision-content .raw-reason').textContent.length>10})")
            assert result['title']==expected and result['steps']==6 and result['selected']==f'tab-{i}' and result['hasRawReason'],result
            tabs.append(result)
        await js("document.querySelector('[data-video-turn=\"1\"]').click()")
        timeline=await js("({tab:document.querySelector('.tabs [aria-selected=true]').id,time:document.getElementById('episode-video').currentTime})")
        assert timeline['tab']=='tab-1' and 2.8<=timeline['time']<=3.2,timeline
        await js("document.querySelector('#grounding .img-click').click()")
        assert await js("document.getElementById('image-dialog').open")
        await js("document.getElementById('close-dialog').click()")
        await call('Browser.setDownloadBehavior',{'behavior':'allow','downloadPath':str(out/'downloads')})
        await js("document.getElementById('download-evidence').click();document.getElementById('download-video').click()")
        for _ in range(100):
            files=list((out/'downloads').glob('*')) if (out/'downloads').exists() else []
            if len(files)==2 and not any(x.suffix=='.crdownload' for x in files):break
            await asyncio.sleep(.1)
        else:raise RuntimeError('Downloads incomplete')
        exported=next(p for p in files if p.suffix=='.json');exported_json=json.loads(exported.read_text())
        assert len(exported_json['runtime']['decision_probe']['turns'])==3 and len(exported_json['preflight']['rows'])==8
        webm=next(p for p in files if p.suffix=='.webm')
        assert hashlib.sha256(webm.read_bytes()).hexdigest()==exported_json['presentation']['video']['sha256']
        structure=await js("({preflightCards:document.querySelectorAll('.preflight-card').length,sections:document.querySelectorAll('main>section').length,overflow:document.documentElement.scrollWidth>innerWidth,broken:[...document.images].filter(x=>!x.complete||!x.naturalWidth).length,evidenceBindings:D.provenance.evidence_binding_count,embeddedOnly:[...document.images].every(x=>x.src.startsWith('data:')),currentSourceIdentity:D.identity.source_frame_id})")
        assert structure['preflightCards']==8 and structure['sections']==6 and not structure['overflow'] and structure['broken']==0 and structure['evidenceBindings']==5 and structure['embeddedOnly'],structure
        await js("document.documentElement.style.scrollBehavior='auto';window.scrollTo(0,0)");await asyncio.sleep(.3)
        shot=await call('Page.captureScreenshot',{'format':'png','fromSurface':True,'clip':{'x':0,'y':0,'width':1440,'height':1000,'scale':1}})
        (out/'desktop.png').write_bytes(base64.b64decode(shot['data']))
        await js("document.getElementById('tab-2').click();document.getElementById('decisions').scrollIntoView()")
        await asyncio.sleep(.35)
        shot=await call('Page.captureScreenshot',{'format':'png','fromSurface':True})
        (out/'decision3.png').write_bytes(base64.b64decode(shot['data']))
        await js("document.querySelector('#decision-content .raw-reason').scrollIntoView({behavior:'instant',block:'start'})")
        await asyncio.sleep(.15)
        shot=await call('Page.captureScreenshot',{'format':'png','fromSurface':True});(out/'decision3_reason.png').write_bytes(base64.b64decode(shot['data']))
        await call('Emulation.setDeviceMetricsOverride',{'width':390,'height':844,'deviceScaleFactor':1,'mobile':True})
        await js("window.scrollTo(0,0)");await asyncio.sleep(.35)
        mobile=await js("({width:innerWidth,overflow:document.documentElement.scrollWidth>innerWidth,selected:document.querySelector('.tabs [aria-selected=true]').id})")
        if mobile['width']!=390 or mobile['overflow']:
            diagnostics=await js("({viewport:visualViewport.width,bodyWidth:document.body.clientWidth,elements:[...document.querySelectorAll('body *')].filter(e=>{const r=e.getBoundingClientRect();return r.width>390&&getComputedStyle(e).position!=='fixed'&&e.tagName!=='SCRIPT'&&e.tagName!=='STYLE'}).slice(0,45).map(e=>({tag:e.tagName,id:e.id,cls:e.className,width:e.getBoundingClientRect().width,scroll:e.scrollWidth}))})")
            (out/'mobile_diagnostic.json').write_text(json.dumps(diagnostics,ensure_ascii=False,indent=2)+'\n')
            shot=await call('Page.captureScreenshot',{'format':'png','fromSurface':True});(out/'mobile_failure.png').write_bytes(base64.b64decode(shot['data']))
        assert mobile['width']==390 and not mobile['overflow'],mobile
        shot=await call('Page.captureScreenshot',{'format':'png','fromSurface':True});(out/'mobile.png').write_bytes(base64.b64decode(shot['data']))
        remote=[x for x in network if x.startswith(('http:','https:'))]
        assert not remote and not exceptions,(remote,exceptions)
        return {'embedded_video':video,'playback':playback,'seek':seek,'decision_tabs':tabs,'timeline_seek':timeline,
            'downloaded_files':[{'name':p.name,'bytes':p.stat().st_size} for p in files],
            'structure':structure,'mobile':mobile,'external_http_requests':remote,'javascript_exceptions':exceptions}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();report=a.report.resolve();out=a.output_dir.resolve();out.mkdir(exist_ok=False)
    s=Structure();s.feed(report.read_text());assert not s.external and len(s.identifiers)==len(set(s.identifiers))
    with tempfile.TemporaryDirectory(prefix='qwen-single-html-') as profile:
        with (out/'chromium.log').open('w') as log:
            proc=subprocess.Popen([str(Path.home()/'.cache/ms-playwright/chromium-1140/chrome-linux/chrome'),'--headless','--no-sandbox','--disable-gpu','--disable-dev-shm-usage','--no-first-run','--window-size=1440,1000','--force-device-scale-factor=1','--autoplay-policy=no-user-gesture-required','--remote-debugging-port=0',f'--user-data-dir={profile}','about:blank'],stdout=log,stderr=subprocess.STDOUT)
            try:
                for _ in range(100):
                    port=Path(profile)/'DevToolsActivePort'
                    if port.exists():break
                    if proc.poll() is not None:raise RuntimeError('Browser exited')
                    time.sleep(.1)
                else:raise RuntimeError('Browser endpoint timeout')
                result=asyncio.run(verify(report,out,int(port.read_text().splitlines()[0])))
            finally:
                proc.terminate();proc.wait(timeout=10)
    result.update(created_utc=datetime.now(timezone.utc).isoformat(),report_sha256=hashlib.sha256(report.read_bytes()).hexdigest(),report_bytes=report.stat().st_size,all_checks_passed=True)
    (out/'check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');shutil.copy2(__file__,out/Path(__file__).name)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
