"""Real browser checks for the complete recorded-frame player and decision tabs."""
import argparse
import asyncio
import base64
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request

import websockets
from check_newviews_presentation import References


async def browser(run,port,out):
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/json') as response:
        page=next(x for x in json.load(response) if x['type']=='page')
    async with websockets.connect(page['webSocketDebuggerUrl'],max_size=10*1024*1024) as ws:
        number=0
        async def call(method,params=None):
            nonlocal number
            number+=1;n=number
            await ws.send(json.dumps({'id':n,'method':method,'params':params or {}}))
            while True:
                answer=json.loads(await ws.recv())
                if answer.get('id')==n:
                    if 'error' in answer:raise RuntimeError(answer)
                    return answer.get('result',{})
        async def js(expression):
            result=await call('Runtime.evaluate',{'expression':expression,'returnByValue':True})
            if 'exceptionDetails' in result:raise RuntimeError(result)
            return result['result'].get('value')
        await call('Page.enable');await call('Emulation.setDeviceMetricsOverride',{'width':1440,'height':1000,'deviceScaleFactor':1,'mobile':False})
        await call('Page.navigate',{'url':(run/'index.html').as_uri()})
        for _ in range(100):
            if await js("location.href.endsWith('index.html')&&document.readyState==='complete'&&[...document.images].every(x=>x.complete&&x.naturalWidth>0)"):break
            await asyncio.sleep(.1)
        else:raise RuntimeError('Page/images did not load')
        desktop=await js("({cards:document.querySelectorAll('article').length,allVisible:document.querySelectorAll('article:not([hidden])').length,preflightDetails:document.querySelectorAll('section:last-of-type details').length,overflow:document.documentElement.scrollWidth>innerWidth})")
        assert desktop=={'cards':3,'allVisible':3,'preflightDetails':8,'overflow':False},desktop
        await asyncio.sleep(.7)
        shot=await call('Page.captureScreenshot',{'format':'png','fromSurface':True,'clip':{'x':0,'y':0,'width':1440,'height':1000,'scale':1}});(out/'desktop.png').write_bytes(base64.b64decode(shot['data']))
        selected=await js("document.querySelector('button[data-turn=\"2\"]').click();({visible:[...document.querySelectorAll('article:not([hidden])')].map(x=>x.id)})")
        assert selected['visible']==['turn2'],selected
        await js("document.querySelector('button[data-turn=\"all\"]').click();document.getElementById('seek').value=45;document.getElementById('seek').dispatchEvent(new Event('input'))")
        for _ in range(100):
            if await js("document.getElementById('episode').complete&&document.getElementById('episode').naturalWidth>0"):break
            await asyncio.sleep(.05)
        seek=await js("({frame:document.getElementById('frame').textContent,source:document.getElementById('episode').getAttribute('src')})")
        assert seek=={'frame':'46 / 46','source':'episode_frames/045.png'},seek
        await js("document.getElementById('play').click()")
        await asyncio.sleep(.25)
        played=await js("document.getElementById('frame').textContent")
        await js("document.getElementById('play').click()")
        assert played!='46 / 46',played
        await call('Emulation.setDeviceMetricsOverride',{'width':390,'height':844,'deviceScaleFactor':1,'mobile':True})
        await asyncio.sleep(.15)
        mobile=await js("({width:innerWidth,overflow:document.documentElement.scrollWidth>innerWidth,cards:document.querySelectorAll('article:not([hidden])').length})")
        assert mobile=={'width':390,'overflow':False,'cards':3},mobile
        shot=await call('Page.captureScreenshot',{'format':'png'});(out/'mobile.png').write_bytes(base64.b64decode(shot['data']))
        return {'desktop':desktop,'selected_last_decision':selected,'seek_to_last_recorded_frame':seek,'play_advances_frame':played,'mobile':mobile}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--attempt',type=int,default=1);args=parser.parse_args()
    run=args.run_dir.resolve();out=run/('presentation' if args.attempt==1 else f'presentation_v{args.attempt}');out.mkdir(exist_ok=False)
    refs=References();refs.feed((run/'index.html').read_text());refs.paths+=re.findall(r'\]\(([^)]+)\)',(run/'REPORT.md').read_text())
    missing=sorted({n for n in refs.paths if not (run/n).is_file()})
    assert not missing,missing
    assert len(list((run/'episode_frames').glob('*.png')))==46
    with tempfile.TemporaryDirectory(prefix='qwen-agent-browser-') as profile:
        with (out/'chromium.log').open('w') as log:
            proc=subprocess.Popen([str(Path.home()/'.cache/ms-playwright/chromium-1140/chrome-linux/chrome'),'--headless','--no-sandbox','--disable-gpu','--disable-dev-shm-usage','--no-first-run','--window-size=1440,1000','--force-device-scale-factor=1','--remote-debugging-port=0',f'--user-data-dir={profile}','about:blank'],stdout=log,stderr=subprocess.STDOUT)
            try:
                for _ in range(100):
                    port=Path(profile)/'DevToolsActivePort'
                    if port.exists():break
                    if proc.poll() is not None:raise RuntimeError('Browser exited')
                    time.sleep(.1)
                else:raise RuntimeError('Browser endpoint timeout')
                result=asyncio.run(browser(run,int(port.read_text().splitlines()[0]),out))
            finally:
                proc.terminate();proc.wait(timeout=10)
    result.update(created_utc=datetime.now(timezone.utc).isoformat(),local_references=len(refs.paths),missing=[],complete_recorded_frames=46,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');shutil.copy2(__file__,out/Path(__file__).name)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
