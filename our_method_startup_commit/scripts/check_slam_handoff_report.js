const {chromium}=require('/tmp/navigation-report-browser/node_modules/playwright');
const fs=require('fs'),path=require('path'),os=require('os'),assert=require('assert/strict');
(async()=>{
 const root=path.resolve(process.argv[2]),temp=fs.mkdtempSync(path.join(os.tmpdir(),'kitchen-fine-report-'));
 const html=path.join(root,'SLAM_Handoff_MPC_Recovery_Report.html'),detached=path.join(temp,'report.html');fs.copyFileSync(html,detached);
 const source='file://'+detached,errors=[],requests=[];
 const browser=await chromium.launch({executablePath:'/tmp/navigation-report-chrome/chrome-linux64/chrome',headless:true,args:['--no-sandbox','--disable-dev-shm-usage']});
 try{
  const page=await browser.newPage({viewport:{width:1440,height:1050}});
  page.on('pageerror',e=>errors.push(String(e)));page.on('request',r=>{if(r.url()!==source&&!r.url().startsWith('data:')&&!r.url().startsWith('blob:'))requests.push(r.url())});
  await page.goto(source,{waitUntil:'load',timeout:60000});await page.waitForFunction(()=>window.relativeReport&&document.querySelector('#vl').readyState>=2);
  const analysis=JSON.parse(fs.readFileSync(path.join(root,'analysis.json')));assert.equal(analysis.trials.length,15);
  assert.deepEqual(await page.evaluate(()=>window.relativeReport.data),analysis);
  const media=[];
  for(const row of analysis.trials){
   await page.selectOption('#case',row.case_id);await page.selectOption('#left',row.mode);
   await page.waitForFunction(()=>document.getElementById('vl').readyState>=2);
   const info=await page.locator('#vl').evaluate(async v=>{
    v.currentTime=Math.min(.4,v.duration/2);if(v.seeking)await new Promise(r=>v.addEventListener('seeked',r,{once:true}));
    const c=document.createElement('canvas');c.width=64;c.height=48;const x=c.getContext('2d');x.drawImage(v,0,0,64,48);const p=x.getImageData(0,0,64,48).data;
    let mean=0,square=0;for(let i=0;i<p.length;i+=4){let y=(p[i]+p[i+1]+p[i+2])/3;mean+=y;square+=y*y}mean/=p.length/4;square/=p.length/4;
    return {width:v.videoWidth,height:v.videoHeight,duration:v.duration,variance:square-mean*mean,embedded:v.src.startsWith('data:video/mp4;base64,')};
   });assert.equal(info.width,640);assert.equal(info.height,480);assert(info.embedded&&info.variance>10);assert(Math.abs(info.duration-row.frames/10)<.03);
   assert((await page.locator('#rl').innerText()).includes((row.position_error_m*100).toFixed(2)+' cm'));media.push({case:row.case_id,mode:row.mode,...info});
  }
  const downloadPromise=page.waitForEvent('download');await page.click('#download');
  const download=await downloadPromise;const downloaded=await download.path();
  assert.deepEqual(JSON.parse(fs.readFileSync(downloaded,'utf8')),analysis);
  await page.selectOption('#case',analysis.trials[0].case_id);await page.selectOption('#left','restored_mpc');await page.selectOption('#right','recovery_mpc');
  await page.waitForFunction(()=>document.querySelector('#vl').readyState>=2&&document.querySelector('#vr').readyState>=2);
  const plot=await page.locator('#plot').evaluate(x=>({complete:x.complete,width:x.naturalWidth}));assert(plot.complete&&plot.width>500);
  await page.waitForTimeout(400);
  const desktopOverflow=await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth);await page.screenshot({path:path.join(root,'report_desktop.png'),fullPage:true});
  await page.setViewportSize({width:390,height:844});const mobileOverflow=await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth);await page.screenshot({path:path.join(root,'report_mobile.png'),fullPage:true});
  assert(!desktopOverflow&&!mobileOverflow);assert.deepEqual(errors,[]);assert.deepEqual(requests,[]);
  const result={passed:true,detached_standalone_html:true,desktopOverflow,mobileOverflow,errors,externalRequests:requests,embedded_json_exact_match:true,all_fifteen_case_modes_checked:true,media};
  fs.writeFileSync(path.join(root,'report_browser_validation.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result));
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exit(1)});
