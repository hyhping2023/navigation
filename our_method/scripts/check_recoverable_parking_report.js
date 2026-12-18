const {chromium}=require('/tmp/navigation-report-browser/node_modules/playwright');
const fs=require('fs'),path=require('path'),os=require('os'),assert=require('assert/strict');
(async()=>{
 const root=path.resolve(process.argv[2]);
 const temp=fs.mkdtempSync(path.join(os.tmpdir(),'recoverable-parking-report-'));
 const detached=path.join(temp,'report.html');
 fs.copyFileSync(path.join(root,'Recoverable_Parking_MPC_Report.html'),detached);
 const url='file://'+detached,errors=[],requests=[];
 const browser=await chromium.launch({executablePath:'/tmp/navigation-report-chrome/chrome-linux64/chrome',headless:true,args:['--no-sandbox','--disable-dev-shm-usage']});
 try{
  const page=await browser.newPage({viewport:{width:1440,height:1050}});
  page.on('pageerror',e=>errors.push(String(e)));
  page.on('request',r=>{if(r.url()!==url&&!r.url().startsWith('data:')&&!r.url().startsWith('blob:'))requests.push(r.url())});
  await page.goto(url,{waitUntil:'load',timeout:60000});
  await page.waitForFunction(()=>window.recoveryReport);
  const analysis=JSON.parse(fs.readFileSync(path.join(root,'analysis.json')));
  assert.equal(analysis.trials.length,12);assert.equal(analysis.unique_initial_states,6);
  assert.deepEqual(await page.evaluate(()=>window.recoveryReport.data),analysis);
  const media=[];
  for(const row of analysis.trials){
   await page.selectOption('#case',row.case_id);await page.selectOption('#left',row.mode);
   await page.waitForFunction(()=>{const v=document.getElementById('vl');return v.readyState>=2&&v.currentSrc===v.src});
   const info=await page.locator('#vl').evaluate(async v=>{
    v.currentTime=Math.min(.4,v.duration/2);
    if(v.seeking)await new Promise(r=>v.addEventListener('seeked',r,{once:true}));
    const c=document.createElement('canvas');c.width=64;c.height=48;
    const x=c.getContext('2d');x.drawImage(v,0,0,64,48);const pixels=x.getImageData(0,0,64,48).data;
    let sum=0,square=0;for(let i=0;i<pixels.length;i+=4){const y=(pixels[i]+pixels[i+1]+pixels[i+2])/3;sum+=y;square+=y*y}const n=pixels.length/4;
    return {width:v.videoWidth,height:v.videoHeight,duration:v.duration,variance:square/n-(sum/n)**2,embedded:v.src.startsWith('data:video/mp4;base64,')};
   });
   assert.equal(info.width,640);assert.equal(info.height,480);
   assert(info.embedded&&info.variance>10);assert(Math.abs(info.duration-row.frames/10)<.03);
   const label=await page.locator('#rl').innerText();
   assert(label.includes(row.duration_sim_s.toFixed(1)+' 秒'));
   assert(label.includes('换向 '+row.direction_changes+' 次'));
   assert(label.includes((row.path_length_m*100).toFixed(1)+' cm 路程'));
   media.push({case:row.case_id,mode:row.mode,...info});
  }
  const promise=page.waitForEvent('download');await page.click('#download');const download=await promise;
  assert.deepEqual(JSON.parse(fs.readFileSync(await download.path(),'utf8')),analysis);
  await page.waitForFunction(()=>document.getElementById('vh').readyState>=2);
  const historical=await page.locator('#vh').evaluate(v=>({width:v.videoWidth,height:v.videoHeight,duration:v.duration,embedded:v.src.startsWith('data:video/mp4;base64,')}));
  assert.equal(historical.width,640);assert.equal(historical.height,480);assert(historical.embedded);
  assert(Math.abs(historical.duration-analysis.historical_free_mpc_reference.frames/10)<.03);
  await page.selectOption('#case','task_000047_a00');await page.selectOption('#left','staged_mpc');await page.selectOption('#right','recoverable_mpc');
  await page.waitForFunction(()=>document.getElementById('vl').readyState>=2&&document.getElementById('vr').readyState>=2);
  await page.waitForTimeout(300);
  const desktopOverflow=await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth);
  await page.screenshot({path:path.join(root,'report_desktop.png'),fullPage:true});
  await page.setViewportSize({width:390,height:844});
  const mobileOverflow=await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth);
  await page.screenshot({path:path.join(root,'report_mobile.png'),fullPage:true});
  assert(!desktopOverflow&&!mobileOverflow);assert.deepEqual(errors,[]);assert.deepEqual(requests,[]);
  fs.writeFileSync(path.join(root,'report_browser_validation.json'),JSON.stringify({passed:true,
   detached_standalone_html:true,desktopOverflow,mobileOverflow,errors,externalRequests:requests,
   embedded_json_exact_match:true,all_12_video_modes_checked:true,historical_reference_video:historical,media},null,2));
  console.log(JSON.stringify({passed:true,videos:media.length,desktopOverflow,mobileOverflow,externalRequests:requests}));
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exit(1)});
