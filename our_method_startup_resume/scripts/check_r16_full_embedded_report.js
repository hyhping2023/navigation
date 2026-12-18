const {chromium}=require('/tmp/navigation-report-browser/node_modules/playwright');
const fs=require('fs'),path=require('path'),os=require('os'),assert=require('assert/strict');
const {pathToFileURL}=require('url');

(async()=>{
  const root=path.resolve(process.argv[2]);
  const analysis=JSON.parse(fs.readFileSync(path.join(root,'full_test_analysis.json'),'utf8'));
  const embedding=JSON.parse(fs.readFileSync(path.join(root,'embedded_media_validation.json'),'utf8'));
  const expectedSize=embedding.video_size||[640,480];
  const detached=path.join(fs.mkdtempSync(path.join(os.tmpdir(),'r16-test24-embedded-')),'report.html');
  fs.copyFileSync(path.join(root,'index.html'),detached);
  const source=pathToFileURL(detached).href,errors=[],requests=[],media=[];
  const browser=await chromium.launch({
    executablePath:'/tmp/navigation-report-chrome/chrome-linux64/chrome',headless:true,
    args:['--no-sandbox','--disable-dev-shm-usage']
  });
  try{
    const context=await browser.newContext({viewport:{width:1440,height:1000},acceptDownloads:true});
    await context.setOffline(true);
    const page=await context.newPage();
    page.on('pageerror',error=>errors.push(String(error)));
    page.on('request',request=>{
      const url=request.url();
      if(url!==source&&!url.startsWith('data:')&&!url.startsWith('blob:'))requests.push(url);
    });
    await page.goto(source,{waitUntil:'load',timeout:120000});
    assert.equal(await page.locator('video').count(),24);
    assert.equal(await page.locator('tbody tr').count(),24);
    const text=await page.locator('body').innerText();
    assert(text.includes('严格成功 7/24')&&text.includes('实用成功 15/24')&&text.includes('碰撞 0/24'));
    for(const row of analysis.results){
      const video=page.locator(`video[data-case-id="${row.id}"]`);
      const info=await video.evaluate(async v=>{
        const src=v.getAttribute('src');
        const wait=event=>new Promise((resolve,reject)=>{
          const timeout=setTimeout(()=>reject(new Error(`${v.dataset.caseId}: ${event} timeout`)),15000);
          v.addEventListener(event,()=>{clearTimeout(timeout);resolve()},{once:true});
          v.addEventListener('error',()=>{clearTimeout(timeout);reject(new Error(`${v.dataset.caseId}: media error ${v.error?.code}`))},{once:true});
        });
        v.muted=true;v.preload='auto';
        const loaded=wait('loadeddata');v.load();await loaded;
        const duration=v.duration,width=v.videoWidth,height=v.videoHeight;
        const seek=wait('seeked');v.currentTime=Math.min(.3,v.duration/2);await seek;
        const canvas=document.createElement('canvas');canvas.width=64;canvas.height=48;
        const ctx=canvas.getContext('2d');ctx.drawImage(v,0,0,64,48);
        const pixels=ctx.getImageData(0,0,64,48).data;
        let sum=0,squared=0;
        for(let i=0;i<pixels.length;i+=4){const y=(pixels[i]+pixels[i+1]+pixels[i+2])/3;sum+=y;squared+=y*y}
        const mean=sum/(pixels.length/4),variance=squared/(pixels.length/4)-mean*mean;
        const before=v.currentTime;await v.play();await new Promise(resolve=>setTimeout(resolve,180));
        const advanced=v.currentTime>before+.02;v.pause();
        v.preload='none';v.removeAttribute('src');v.load();v.setAttribute('src',src);
        return {embedded:src.startsWith('data:video/mp4;base64,'),posterEmbedded:v.poster.startsWith('data:image/'),
          width,height,duration,variance,playbackAdvanced:advanced};
      });
      assert(info.embedded&&info.posterEmbedded&&info.playbackAdvanced&&info.variance>10,row.id);
      assert.equal(info.width,expectedSize[0]);assert.equal(info.height,expectedSize[1]);
      assert(Math.abs(info.duration-row.frames/10)<.03,row.id);
      media.push({id:row.id,...info});
    }
    const downloadPromise=page.waitForEvent('download');
    await page.locator('a[download="full_test_analysis.json"]').click();
    const download=await downloadPromise;
    assert.deepEqual(JSON.parse(fs.readFileSync(await download.path(),'utf8')),analysis);
    await page.locator(`a[href="#video-${analysis.results[0].id}"]`).click();
    const jump=await page.locator(`#video-${analysis.results[0].id}`).evaluate(card=>{
      const box=card.getBoundingClientRect();return box.top>=0&&box.top<innerHeight;
    });
    assert(jump);
    await page.evaluate(()=>scrollTo(0,0));
    const desktopOverflow=await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth);
    await page.screenshot({path:path.join(root,'embedded_report_desktop.png'),fullPage:true});
    await page.setViewportSize({width:390,height:844});
    const mobileOverflow=await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth);
    await page.screenshot({path:path.join(root,'embedded_report_mobile.png'),fullPage:true});
    assert(!desktopOverflow&&!mobileOverflow);assert.deepEqual(errors,[]);assert.deepEqual(requests,[]);
    const result={passed:true,detached_single_file:true,browser_offline:true,embedded_videos:media.length,videoSize:expectedSize,
      all_videos_played_and_seeked:true,all_videos_decoded_nonblank_frames:true,
      downloaded_analysis_matches_original:true,table_video_navigation:true,
      desktopOverflow,mobileOverflow,errors,externalRequests:requests,media};
    fs.writeFileSync(path.join(root,'report_browser_validation.json'),JSON.stringify(result,null,2)+'\n');
    console.log(JSON.stringify({passed:true,embedded_videos:media.length,detached_single_file:true,
      all_videos_played_and_seeked:true,externalRequests:requests.length}));
  }finally{await browser.close()}
})().catch(error=>{console.error(error);process.exit(1)});
