const fs=require('fs');const path=require('path');
const {chromium}=require('/tmp/navigation-report-browser/node_modules/playwright');
(async()=>{
 const folder=path.resolve(process.argv[2]);const summary=JSON.parse(fs.readFileSync(path.join(folder,'navigation_summary.json')));
 const temporary='/dev/shm/navigation_v4_report_v1';fs.mkdirSync(temporary,{recursive:true});process.env.TMPDIR=temporary;
 const browser=await chromium.launch({executablePath:'/tmp/navigation-report-chrome/chrome-linux64/chrome',headless:true,args:['--no-sandbox','--disable-dev-shm-usage']});
 const page=await browser.newPage({viewport:{width:1500,height:1100}});const errors=[];const requests=[];
 page.on('pageerror',e=>errors.push(String(e)));page.on('request',r=>{if(/^https?:/.test(r.url()))requests.push(r.url())});
 await page.goto('file://'+path.join(folder,'index.html'),{waitUntil:'load',timeout:120000});
 await page.waitForFunction(()=>window.__embeddedReview?.data&&document.querySelector('#loadState').textContent.includes('已加载'),null,{timeout:120000});
 const count=await page.evaluate(()=>window.__embeddedReview.manifest.length);const checks=[];
 for(let i=0;i<count;i++){
  await page.selectOption('#case',String(i));
  await page.waitForFunction(i=>window.__embeddedReview.active===i&&window.__embeddedReview.data?.summary.case===window.__embeddedReview.manifest[i].name&&document.querySelector('#loadState').textContent.includes('已加载'),i,{timeout:120000});
  await page.waitForFunction(()=>document.querySelector('#video').readyState>=2,null,{timeout:120000});
  const name=await page.evaluate(()=>window.__embeddedReview.data.summary.case);
  await page.evaluate(async()=>{const v=document.querySelector('#video');v.muted=true;await v.play()});
  await page.waitForFunction(()=>document.querySelector('#video').currentTime>.1);
  await page.evaluate(()=>document.querySelector('#video').pause());
  for(const fraction of [0,.5,.99]){
   await page.evaluate(f=>window.__embeddedReview.seek(window.__embeddedReview.data.summary.sim_seconds*f),fraction);
   await page.waitForTimeout(120);
   const causal=await page.evaluate(()=>{const r=window.__embeddedReview;return !r.snapshot||r.snapshot.time_s<=r.now+1e-7&&(!r.cloud||r.cloud.time_s<=r.snapshot.time_s+1e-7)});
   if(!causal)throw Error('noncausal display '+name);
  }
  for(const mode of ['local','longterm','fused']){await page.selectOption('#v4MapMode',mode);await page.waitForTimeout(100);}  await page.check('#v3Centers');await page.waitForTimeout(150);await page.uncheck('#v3Centers');await page.uncheck('#v3Circle');await page.check('#v3Circle');
  await page.check('#cameraView');await page.waitForTimeout(150);await page.uncheck('#cameraView');await page.click('#topView');await page.click('#resetView');
  const stats=await page.evaluate(()=>({points:window.__embeddedReview.stats.drawnPoints,obstacles:window.__embeddedReview.stats.obstaclePoints,video:document.querySelector('#video').duration,case:window.__embeddedReview.data.summary.case}));
  checks.push(stats);
 }
 const counts={cold:0,transfer:0};const groups=await page.locator('#group option').evaluateAll(options=>options.map(o=>o.value).filter(v=>v!=='all'));
 for(const group of groups){await page.selectOption('#group',group);counts[group]=await page.locator('#case option').count();}
 const {cold,transfer}=counts;if(cold+transfer!==count)throw Error('group count mismatch');
 await page.selectOption('#group','all');await page.waitForFunction(()=>document.querySelector('#loadState').textContent.includes('已加载'));
 await page.waitForFunction(()=>document.querySelector('#video').readyState>=2);
 await page.waitForTimeout(200);
 const b=await page.locator('#cloud').boundingBox();await page.mouse.move(b.x+b.width*.5,b.y+b.height*.5);await page.mouse.down();await page.mouse.move(b.x+b.width*.6,b.y+b.height*.6);await page.mouse.up();
 await page.screenshot({path:path.join(folder,'report_desktop.png'),fullPage:true});
 await page.setViewportSize({width:390,height:844});await page.screenshot({path:path.join(folder,'report_mobile.png'),fullPage:true});
 const overflow=await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth);
 if(overflow||errors.length||requests.length)throw Error(JSON.stringify({overflow,errors,requests}));
 const result={passed:true,case_count:count,planned:summary.planned,playback_and_seek_checks:checks,group_counts:{cold,transfer},causal_cloud_map_times:true,camera_view_and_orbit_controls:true,mobile_width:390,mobile_no_overflow:true,external_network_requests:requests,page_errors:errors};
 fs.writeFileSync(path.join(folder,'browser_validation.json'),JSON.stringify(result,null,2)+'\n');
 await browser.close();console.log(JSON.stringify({passed:true,cases:count,cold,transfer}));
})().catch(e=>{console.error(e);process.exit(1)});
