"""Check local assets and real Chromium filtering at desktop/mobile sizes."""
import argparse
import asyncio
import base64
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time
import urllib.request

import websockets


class References(HTMLParser):
    def __init__(self):
        super().__init__();self.paths=[]
    def handle_starttag(self, tag, attrs):
        self.paths.extend(v for k,v in attrs if k in ['src','href'] and v and not v.startswith(('http:','https:','#','data:')))


async def check(run, port, out):
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/json') as response:
        target=next(x for x in json.load(response) if x['type']=='page')
    async with websockets.connect(target['webSocketDebuggerUrl'],max_size=12*1024*1024) as ws:
        sequence=0
        async def call(method, params=None):
            nonlocal sequence
            sequence+=1;request_id=sequence
            await ws.send(json.dumps({'id':request_id,'method':method,'params':params or {}}))
            while True:
                result=json.loads(await ws.recv())
                if result.get('id')==request_id:
                    if 'error' in result:raise RuntimeError(result)
                    return result.get('result',{})
        async def js(expression):
            result=await call('Runtime.evaluate',{'expression':expression,'returnByValue':True})
            if 'exceptionDetails' in result:raise RuntimeError(result)
            return result['result'].get('value')
        await call('Page.enable')
        await call('Emulation.setDeviceMetricsOverride',{'width':1440,'height':1000,'deviceScaleFactor':1,'mobile':False})
        await call('Page.navigate',{'url':(run/'index.html').as_uri()})
        for _ in range(100):
            if await js("location.href.endsWith('/index.html') && document.readyState==='complete'"):break
            await asyncio.sleep(.1)
        else:raise RuntimeError('Page did not load')
        await js("document.querySelector('details').open=true")
        for _ in range(100):
            if await js("[...document.images].every(x=>x.complete&&x.naturalWidth>0)"):break
            await asyncio.sleep(.1)
        else:
            raise RuntimeError(await js("[...document.images].map(x=>({src:x.src,complete:x.complete,width:x.naturalWidth}))"))
        await js("document.querySelector('details').open=false")
        initial=await js("({cards:document.querySelectorAll('article').length,visible:document.querySelectorAll('article:not([hidden])').length,outputs:document.querySelectorAll('pre').length,count:document.querySelector('#count').textContent,overflow:document.documentElement.scrollWidth>innerWidth,brokenVisibleImages:[...document.images].filter(x=>x.getClientRects().length&&(!x.complete||!x.naturalWidth)).length})")
        assert initial['cards']==initial['visible']==72 and initial['outputs']==144 and not initial['overflow'] and initial['brokenVisibleImages']==0,initial
        screenshot=await call('Page.captureScreenshot',{'format':'png'})
        (out/'desktop.png').write_bytes(base64.b64decode(screenshot['data']))
        filters=[]
        for key,value,expected in [('target','sink basin',24),('group','positive',14),('failure','true',6),('kind','original',4)]:
            count=await js(f"document.getElementById({json.dumps(key)}).value={json.dumps(value)};document.getElementById({json.dumps(key)}).dispatchEvent(new Event('change'));document.querySelectorAll('article:not([hidden])').length")
            assert count==expected,(key,count,expected)
            filters.append({'set':key,'value':value,'visible':count})
        await js("['target','group','failure','kind'].forEach(k=>{document.getElementById(k).value='';document.getElementById(k).dispatchEvent(new Event('change'));})")
        await call('Emulation.setDeviceMetricsOverride',{'width':390,'height':844,'deviceScaleFactor':1,'mobile':True})
        await asyncio.sleep(.2)
        mobile=await js("({visible:document.querySelectorAll('article:not([hidden])').length,overflow:document.documentElement.scrollWidth>innerWidth,width:innerWidth})")
        assert mobile['visible']==72 and not mobile['overflow'] and mobile['width']==390,mobile
        screenshot=await call('Page.captureScreenshot',{'format':'png'})
        (out/'mobile.png').write_bytes(base64.b64decode(screenshot['data']))
        return {'desktop':initial,'filters':filters,'mobile':mobile}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--attempt',type=int,default=1)
    args=parser.parse_args();run=args.run_dir.resolve();out=run/('presentation' if args.attempt==1 else f'presentation_v{args.attempt}');out.mkdir(exist_ok=False)
    refs=References();refs.feed((run/'index.html').read_text())
    refs.paths.extend(re.findall(r'\]\(([^)]+)\)',(run/'REPORT.md').read_text()))
    missing=sorted({x for x in refs.paths if not x.startswith(('http:','https:')) and not (run/x).is_file()})
    if missing:raise RuntimeError({'missing':missing})
    chrome=Path.home()/'.cache/ms-playwright/chromium-1140/chrome-linux/chrome'
    with tempfile.TemporaryDirectory(prefix='qwen-newviews-browser-') as profile:
        with (out/'chromium.log').open('w') as log:
            proc=subprocess.Popen([str(chrome),'--headless','--no-sandbox','--disable-gpu','--disable-dev-shm-usage','--no-first-run','--no-default-browser-check','--remote-debugging-port=0',f'--user-data-dir={profile}','about:blank'],stdout=log,stderr=subprocess.STDOUT)
            try:
                for _ in range(100):
                    active=Path(profile)/'DevToolsActivePort'
                    if active.exists():break
                    if proc.poll() is not None:raise RuntimeError('Chromium exited; see log')
                    time.sleep(.1)
                else:raise RuntimeError('Chromium endpoint timeout')
                result=asyncio.run(check(run,int(active.read_text().splitlines()[0]),out))
            finally:
                proc.terminate()
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=5)
    result.update(created_utc=datetime.now(timezone.utc).isoformat(),local_references=len(refs.paths),missing=[],browser='cached Chromium 1140; headless, GPU disabled',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    main()
