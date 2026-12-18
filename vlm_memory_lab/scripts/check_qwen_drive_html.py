"""Exercise the offline case study in real Chromium, including filters and video."""
import argparse,asyncio,base64,hashlib,json,subprocess,tempfile,time,urllib.request
from pathlib import Path
import websockets

async def check(report,out,port):
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/json') as f:page=next(x for x in json.load(f) if x['type']=='page')
    async with websockets.connect(page['webSocketDebuggerUrl'],max_size=20*1024*1024) as ws:
        counter=0;exceptions=[];network=[]
        async def call(method,params=None):
            nonlocal counter
            counter+=1;n=counter;await ws.send(json.dumps({'id':n,'method':method,'params':params or {}}))
            while True:
                d=json.loads(await ws.recv())
                if d.get('method')=='Runtime.exceptionThrown':exceptions.append(d['params']['exceptionDetails'])
                if d.get('method')=='Network.requestWillBeSent':network.append(d['params']['request']['url'])
                if d.get('id')==n:
                    if 'error' in d:raise RuntimeError(d)
                    return d.get('result',{})
        async def js(s):
            d=await call('Runtime.evaluate',{'expression':s,'returnByValue':True})
            if 'exceptionDetails' in d:raise RuntimeError(d)
            return d['result'].get('value')
        async def until(s):
            for _ in range(150):
                if await js(s):return
                await asyncio.sleep(.1)
            raise RuntimeError('Timeout: '+s+' exceptions='+str(exceptions))
        async def shot(name):
            d=await call('Page.captureScreenshot',{'format':'png','fromSurface':True});(out/name).write_bytes(base64.b64decode(d['data']))
        await call('Runtime.enable');await call('Network.enable');await call('Page.enable')
        await call('Emulation.setDeviceMetricsOverride',{'width':1440,'height':1000,'deviceScaleFactor':1,'mobile':False})
        await call('Page.navigate',{'url':report.as_uri()})
        await until("window.reportReady===true && [...document.images].filter(x=>x.getAttribute('src')).every(x=>x.complete&&x.naturalWidth>0)")
        structure=await js("({recognition:document.querySelectorAll('#sample option').length,actions:document.querySelectorAll('#actions article').length,spatial:document.querySelectorAll('#spatial-cards article').length,chinese:document.querySelectorAll('#chinese-cards article').length,metrics:document.querySelectorAll('.metric').length,overflow:document.documentElement.scrollWidth>innerWidth})")
        assert structure=={'recognition':72,'actions':6,'spatial':4,'chinese':3,'metrics':4,'overflow':False},structure
        await shot('desktop.png')
        await js("document.getElementById('target').value='sink basin';document.getElementById('target').dispatchEvent(new Event('change'))")
        assert await js("document.querySelectorAll('#sample option').length")==24
        await js("document.getElementById('target').value='all';document.getElementById('outcome').value='fail';document.getElementById('outcome').dispatchEvent(new Event('change'))")
        failures=await js("document.querySelectorAll('#sample option').length")
        assert failures==10,failures
        await js("document.getElementById('outcome').value='uncertain';document.getElementById('outcome').dispatchEvent(new Event('change'))")
        assert await js("document.querySelectorAll('#sample option').length")==4
        await js("document.getElementById('outcome').value='all';document.getElementById('outcome').dispatchEvent(new Event('change'))")
        ids=await js("[...document.querySelectorAll('#sample option')].map(x=>x.value)")
        for id in ids:
            await js(f"document.getElementById('sample').value={json.dumps(id)};document.getElementById('sample').dispatchEvent(new Event('change'))")
            await until("document.getElementById('case-image').complete&&document.getElementById('case-image').naturalWidth>0")
            assert not await js("[...document.querySelectorAll('#boxes rect')].some(x=>[...x.attributes].some(a=>/NaN|Infinity/.test(a.value)))")
        await js("document.getElementById('sample').value='view_03__refrigerator';document.getElementById('sample').dispatchEvent(new Event('change'));document.getElementById('recognition').scrollIntoView({behavior:'instant'})")
        await until("document.getElementById('case-image').complete")
        await asyncio.sleep(.25);await shot('missed_refrigerator.png')
        boxes=await js("document.querySelectorAll('#boxes rect').length")
        await js("document.getElementById('show-27').click()")
        assert await js("document.querySelectorAll('#boxes rect').length")==boxes-1
        await js("document.getElementById('show-27').click();document.getElementById('zoom').click()")
        assert await js("document.getElementById('zoom-dialog').open")
        await js("document.getElementById('close-zoom').click()")
        await until("document.getElementById('scene-video').readyState>=2")
        video=await js("(()=>{let v=document.getElementById('scene-video');return {width:v.videoWidth,height:v.videoHeight,duration:v.duration}})()")
        assert video['width']==480 and video['height']==270 and abs(video['duration']-206)<.1,video
        await js("document.getElementById('scene-video').currentTime=0;document.getElementById('play-video').click()")
        await asyncio.sleep(1.3)
        play=await js("(()=>{let v=document.getElementById('scene-video');return {time:v.currentTime,paused:v.paused,frames:v.getVideoPlaybackQuality().totalVideoFrames}})()")
        assert play['time']>1 and not play['paused'] and play['frames']>=2,play
        await js("document.getElementById('scene-video').pause();document.getElementById('scene-video').currentTime=100")
        await until("!document.getElementById('scene-video').seeking&&Math.abs(document.getElementById('scene-video').currentTime-100)<.1")
        await call('Browser.setDownloadBehavior',{'behavior':'allow','downloadPath':str(out/'downloads')})
        await js("document.getElementById('download-data').click();document.getElementById('download-video').click()")
        for _ in range(100):
            files=list((out/'downloads').glob('*')) if (out/'downloads').exists() else []
            if len(files)==2 and not any(x.suffix=='.crdownload' for x in files):break
            await asyncio.sleep(.1)
        else:raise RuntimeError('Downloads incomplete')
        records=json.loads(next(f for f in files if f.suffix=='.json').read_text());assert len(records['responses']['rows'])==85
        webm=next(f for f in files if f.suffix=='.webm');assert hashlib.sha256(webm.read_bytes()).hexdigest()==records['video_meta']['sha256']
        await js("document.getElementById('planning').scrollIntoView({behavior:'instant'})");await asyncio.sleep(.2);await shot('action_conditions.png')
        await call('Emulation.setDeviceMetricsOverride',{'width':390,'height':844,'deviceScaleFactor':1,'mobile':True})
        await js("window.scrollTo({top:0,behavior:'instant'})");await asyncio.sleep(.25)
        mobile=await js("({width:innerWidth,overflow:document.documentElement.scrollWidth>innerWidth,scrollWidth:document.documentElement.scrollWidth})")
        if mobile['overflow'] or mobile['width']!=390:
            diag=await js("[...document.querySelectorAll('body *')].filter(x=>x.getBoundingClientRect().width>390&&!['SCRIPT','STYLE'].includes(x.tagName)).map(x=>({tag:x.tagName,id:x.id,width:x.getBoundingClientRect().width}))")
            (out/'overflow.json').write_text(json.dumps(diag,indent=2));await shot('mobile_failure.png')
        assert mobile['width']==390 and not mobile['overflow'],mobile
        await shot('mobile.png')
        remote=[x for x in network if x.startswith(('http:','https:'))]
        assert not exceptions and not remote,(exceptions,remote)
        return {'structure':structure,'all_72_samples_rendered':True,'negative_filter_cases':failures,'ambiguous_filter_cases':4,'box_toggle':True,'zoom':True,'video':video,'playback':play,'seek_seconds':100,'json_export_calls':85,'video_export_sha256':records['video_meta']['sha256'],'mobile':mobile,'external_requests':remote,'js_exceptions':exceptions,'all_checks_passed':True}

def main():
    a=argparse.ArgumentParser();a.add_argument('--report',type=Path,required=True);a.add_argument('--output-dir',type=Path,required=True);args=a.parse_args();report=args.report.resolve();out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory(prefix='qwen-drive-report-') as profile:
        with (out/'chromium.log').open('w') as log:
            proc=subprocess.Popen([str(Path.home()/'.cache/ms-playwright/chromium-1140/chrome-linux/chrome'),'--headless','--no-sandbox','--disable-gpu','--disable-dev-shm-usage','--no-first-run','--autoplay-policy=no-user-gesture-required','--remote-debugging-port=0',f'--user-data-dir={profile}','about:blank'],stdout=log,stderr=subprocess.STDOUT)
            try:
                for _ in range(100):
                    port=Path(profile)/'DevToolsActivePort'
                    if port.exists():break
                    time.sleep(.1)
                result=asyncio.run(check(report,out,int(port.read_text().splitlines()[0])))
            finally:proc.terminate();proc.wait(timeout=10)
    result.update(report_bytes=report.stat().st_size,report_sha256=hashlib.sha256(report.read_bytes()).hexdigest());(out/'check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
