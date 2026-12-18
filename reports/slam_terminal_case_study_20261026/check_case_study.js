const {chromium}=require('/tmp/navigation-report-browser/node_modules/playwright');
const fs=require('fs'),path=require('path'),os=require('os'),assert=require('assert/strict'),crypto=require('crypto');
(async()=>{
 const root=path.resolve(process.argv[2]||__dirname),source=path.join(root,'SLAM_Terminal_Case_Study.html');
 const temp=fs.mkdtempSync(path.join(os.tmpdir(),'slam-terminal-study-')),detached=path.join(temp,'study.html');
 fs.copyFileSync(source,detached);const url='file://'+detached,errors=[],requests=[];
 const browser=await chromium.launch({executablePath:'/tmp/navigation-report-chrome/chrome-linux64/chrome',headless:true,args:['--no-sandbox','--disable-dev-shm-usage']});
 try{
  const page=await browser.newPage({viewport:{width:1440,height:1050}});
  page.on('pageerror',e=>errors.push(String(e)));
  page.on('request',r=>{const u=r.url();if(u!==url&&!u.startsWith('data:')&&!u.startsWith('blob:'))requests.push(u)});
  await page.goto(url,{waitUntil:'load',timeout:60000});await page.waitForFunction(()=>window.caseStudy);
  const expected=JSON.parse(fs.readFileSync(path.join(root,'case_study_data.json')));
  assert.deepEqual(await page.evaluate(()=>window.caseStudy.payload.data),expected);
  assert.equal(expected.cases.length,6);assert.equal(expected.protocol.new_experiments_run,0);
  assert.equal(expected.protocol.whole_navigation_with_refinement_evaluated,false);
  await page.waitForFunction(()=>{const v=document.getElementById('after');return v.readyState>=2&&!v.seeking&&Math.abs(v.currentTime-window.caseStudy.current.duration)<.03});
  const media=[],checks=[];
  async function metadata(id){
   await page.waitForFunction(id=>{const v=document.getElementById(id);return v.readyState>=2&&v.currentSrc===v.src},id);
   return await page.locator('#'+id).evaluate(async v=>{
    v.currentTime=Math.min(.4,v.duration/2);if(v.seeking)await new Promise(r=>v.addEventListener('seeked',r,{once:true}));
    const c=document.createElement('canvas');c.width=64;c.height=48;const x=c.getContext('2d');x.drawImage(v,0,0,64,48);
    const p=x.getImageData(0,0,64,48).data;let a=0,b=0;for(let i=0;i<p.length;i+=4){const y=(p[i]+p[i+1]+p[i+2])/3;a+=y;b+=y*y}
    const n=p.length/4;return{width:v.videoWidth,height:v.videoHeight,duration:v.duration,variance:b/n-(a/n)**2,embedded:v.src.startsWith('data:video/mp4;base64,')};
   });
  }
  for(const row of expected.cases){
   await page.click('button[data-id="'+row.id+'"]');
   await page.waitForFunction(id=>window.caseStudyCurrent===id,row.id);
   const after=await metadata('after');assert.equal(after.width,640);assert.equal(after.height,480);assert(after.variance>10&&after.embedded);assert(Math.abs(after.duration-row.frames/10)<.03);
   await page.waitForFunction(()=>document.getElementById('before').complete&&document.getElementById('before').naturalWidth===640);
   assert.equal(await page.locator('#before').evaluate(e=>e.tagName),'IMG');
   assert((await page.locator('#beforeCaption').innerText()).includes('固定显示'));
   await page.click('#end');await page.waitForFunction(t=>Math.abs(window.caseStudy.time-t)<.02,row.duration);
   const current=Number(await page.locator('#liveDistance').innerText());assert(Math.abs(current-row.after_cm)<.011);
   assert((await page.locator('#beforeValue').innerText()).includes(row.before_cm.toFixed(2)));
   const fixed=await page.locator('#before').getAttribute('src');
   if(row.short==='047'){
    await page.click('#peak');await page.waitForFunction(()=>window.caseStudy.time>5);
    assert(Number(await page.locator('#liveDistance').innerText())>26);
    assert.equal(await page.locator('#before').getAttribute('src'),fixed);
    assert((await page.locator('#insightText').innerText()).includes(row.max_distance_cm.toFixed(2)));
   }
   if(!await page.locator('#context').evaluate(d=>d.open))await page.locator('#context summary').click();
   const original=await metadata('original');assert.equal(original.width,640);assert.equal(original.height,480);assert(original.variance>10&&original.embedded);assert(Math.abs(original.duration-row.original_frames/10)<.03);
   assert(await page.locator('#contextPath').evaluate(c=>c.width>0&&c.height>0));
   media.push({case:row.id,after,original});checks.push({case:row.id,held_actual_original_image:true,final_distance_matches:true,aligned_initial_pose:row.handoff_position_difference_m<=.002});
  }
  await page.locator('#context summary').click();
  await page.click('button[data-id="task_000020_a00"]');await metadata('after');
  await page.click('#reset');await page.click('#play');await page.waitForTimeout(450);
  assert(await page.locator('#after').evaluate(v=>!v.paused&&v.currentTime>.15));
  await page.click('#play');assert(await page.locator('#after').evaluate(v=>v.paused));
  await page.selectOption('#rate','2');assert.equal(await page.locator('#after').evaluate(v=>v.playbackRate),2);await page.selectOption('#rate','1');
  await page.locator('#seek').evaluate(e=>{e.value='2.5';e.dispatchEvent(new Event('input',{bubbles:true}))});
  await page.waitForFunction(()=>Math.abs(window.caseStudy.time-2.5)<.02);
  assert((await page.locator('#clock').innerText()).startsWith('2.5'));
  const downloadPromise=page.waitForEvent('download');await page.click('#downloadData');const dl=await downloadPromise;
  assert.deepEqual(JSON.parse(fs.readFileSync(await dl.path(),'utf8')),expected);
  const downloadPlot=page.waitForEvent('download');await page.click('#downloadOverview');const plot=await downloadPlot;
  assert(fs.readFileSync(await plot.path()).equals(fs.readFileSync(path.join(root,'overview.png'))));
  await page.click('#end');await page.waitForFunction(()=>document.getElementById('after').readyState>=2&&!document.getElementById('after').seeking);
  await page.waitForTimeout(150);
  await page.screenshot({path:path.join(root,'case_study_020_desktop.png'),fullPage:true});
  await page.click('button[data-id="task_000047_a00"]');await metadata('after');await page.click('#end');
  await page.waitForFunction(()=>document.getElementById('after').readyState>=2&&!document.getElementById('after').seeking);
  await page.waitForTimeout(150);
  await page.screenshot({path:path.join(root,'case_study_047_desktop.png'),fullPage:true});
  const desktopOverflow=await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth);
  await page.setViewportSize({width:390,height:844});await page.waitForTimeout(150);
  const mobileOverflow=await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth);
  await page.screenshot({path:path.join(root,'case_study_mobile.png'),fullPage:true});
  assert(!desktopOverflow&&!mobileOverflow);assert.deepEqual(errors,[]);assert.deepEqual(requests,[]);
  const receipt={passed:true,report_sha256:crypto.createHash('sha256').update(fs.readFileSync(source)).digest('hex'),detached_single_file:true,cases:6,
   actual_original_stop_image_held_explicitly:true,new_experiments:0,all_12_clips_checked:true,media,checks,
   controls:{play_pause:true,speed:true,slider:true,final_seek:true,recovery_peak_seek:true,case_switch:true,data_export:true,overview_export:true},desktopOverflow,mobileOverflow,errors,externalRequests:requests};
  fs.writeFileSync(path.join(root,'browser_validation.json'),JSON.stringify(receipt,null,2));
  console.log(JSON.stringify({passed:true,cases:6,videos:12,interactive_controls_checked:true,desktopOverflow,mobileOverflow,externalRequests:requests}));
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exit(1)});
