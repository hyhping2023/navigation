/* Browser verification for the standalone export; no navigation execution. */
const {chromium}=require('/tmp/navigation-report-browser/node_modules/playwright');
const fs=require('fs'),path=require('path'),assert=require('assert');
const input=path.resolve(process.argv[2]),folder=path.dirname(input);
let browser;
(async()=>{
 browser=await chromium.launch({executablePath:'/tmp/navigation-report-chrome/chrome-linux64/chrome',headless:true,args:['--no-sandbox','--disable-dev-shm-usage']});
 const page=await browser.newPage({viewport:{width:1450,height:1050}}),errors=[],requests=[],checks=[];
 page.on('pageerror',e=>errors.push(String(e)));page.on('request',r=>{if(/^https?:/.test(r.url()))requests.push(r.url())});
 await page.goto('file://'+input,{timeout:120000,waitUntil:'load'});
 await page.waitForFunction(()=>window.__embeddedReview?.data&&document.getElementById('loadState').textContent.startsWith('已加载'),{timeout:60000});
 const manifest=await page.evaluate(()=>window.__embeddedReview.manifest);
 for(const m of manifest){
  await page.evaluate(i=>{document.getElementById('case').value=i;window.__embeddedReview.setCase(i)},m.index);
  await page.waitForFunction(i=>window.__embeddedReview?.active===i&&document.getElementById('loadState').textContent.startsWith('已加载')&&document.getElementById('video').readyState>=1,m.index,{timeout:60000});
  const check=await page.evaluate(async()=>{
   const r=window.__embeddedReview,d=r.data,v=document.getElementById('video'),time=d.summary.sim_seconds;
   r.seek(time);await new Promise(resolve=>setTimeout(resolve,80));
   const result={case:d.summary.case,frames:d.summary.frames,video_width:v.videoWidth,video_height:v.videoHeight,video_duration:v.duration,
    video_blob:v.src.startsWith('blob:'),last_map:r.snapshot.sequence,semantic_images:d.semantics.length,semantic_calls:d.summary.semantic_calls,
    cloud_frames:d.clouds.frames.length,cloud_time:r.cloud?.time_s,map_time:r.snapshot.time_s,selected_time:r.now,
    current_points:r.stats.drawnPoints,stage:d.summary.outcome,strict:d.summary.strict,
    all_cloud_times_causal:d.clouds.frames.every(f=>f.time_s<=time+1e-8),
    packed_lengths_valid:d.clouds.frames.every(f=>atob(f.data).length===f.count*9)};
   const mode=document.getElementById('cloudMode');mode.value='slices';mode.dispatchEvent(new Event('change'));result.slice_points=r.stats.drawnPoints;
   mode.value='current';mode.dispatchEvent(new Event('change'));result.single_frame_points=r.stats.drawnPoints;
   mode.value='history';mode.dispatchEvent(new Event('change'));
   r.seek(Math.min(time*.5,55));await new Promise(resolve=>setTimeout(resolve,50));
   result.midpoint_causal=r.cloud.time_s<=r.snapshot.time_s+1e-8&&r.snapshot.time_s<=r.now+1e-8;
   return result;
  });
  assert(check.video_blob&&check.video_width===1280&&check.video_height===720,JSON.stringify(check));
  assert(Math.abs(check.video_duration-check.frames/10)<.15,JSON.stringify(check));
  assert(check.last_map===check.frames-1&&check.semantic_images===check.semantic_calls,JSON.stringify(check));
  assert(check.cloud_time<=check.map_time+1e-8&&check.map_time<=check.selected_time+1e-8,JSON.stringify(check));
  assert(check.packed_lengths_valid&&check.midpoint_causal&&check.all_cloud_times_causal&&check.current_points>0,JSON.stringify(check));
  assert(check.slice_points<=check.current_points&&check.single_frame_points>0,JSON.stringify(check));
  await page.setViewportSize({width:390,height:844});
  check.mobile=await page.evaluate(()=>({width:innerWidth,scrollWidth:document.documentElement.scrollWidth}));
  assert(check.mobile.scrollWidth<=check.mobile.width+1,JSON.stringify(check));
  await page.setViewportSize({width:1450,height:1050});checks.push(check);console.log(JSON.stringify({checked:checks.length,total:manifest.length,case:check.case}));
 }
 const focus=manifest.find(m=>m.name==='door_cold_start_05')||manifest[0];
 await page.evaluate(i=>{document.getElementById('case').value=i;window.__embeddedReview.setCase(i)},focus.index);
 await page.waitForFunction(()=>document.getElementById('loadState').textContent.startsWith('已加载')&&document.getElementById('video').readyState>=1);
 await page.evaluate(()=>window.__embeddedReview.seek(55));await page.waitForTimeout(250);
 await page.screenshot({path:path.join(folder,'embedded_desktop.png'),fullPage:true});
 await page.locator('#cloud').screenshot({path:path.join(folder,'embedded_cloud.png')});
 const previous=await page.locator('#cloud').screenshot();const box=await page.locator('#cloud').boundingBox();
 await page.mouse.move(box.x+box.width*.5,box.y+box.height*.5);await page.mouse.down();await page.mouse.move(box.x+box.width*.65,box.y+box.height*.58,{steps:5});await page.mouse.up();
 const after=await page.locator('#cloud').screenshot();assert(!previous.equals(after),'Orbit drag did not change cloud');
 await page.locator('#rays').check();await page.locator('#planeMap').check();await page.locator('#heightColor').check();
 await page.evaluate(()=>window.__embeddedReview.seek(5));
 await page.locator('#play').click();await page.waitForTimeout(700);const advanced=await page.locator('#video').evaluate(v=>v.currentTime);assert(advanced>5.2,'Embedded video playback did not advance');await page.locator('#video').evaluate(v=>v.pause());
 await page.setViewportSize({width:390,height:844});await page.screenshot({path:path.join(folder,'embedded_mobile.png'),fullPage:true});
 assert(!errors.length,JSON.stringify(errors));assert(!requests.length,JSON.stringify(requests));
 const receipt={passed:true,scope:'offline_visualization_browser_checks_not_navigation_tests',cases:checks.length,checks,errors,external_requests:requests,orbit_drag_changed_canvas:true,video_playback_advanced:true};
 fs.writeFileSync(path.join(folder,'browser_validation.json'),JSON.stringify(receipt,null,2)+'\n');await browser.close();console.log(JSON.stringify({passed:true,cases:checks.length}));
})().catch(async e=>{fs.writeFileSync(path.join(folder,'browser_failure.json'),JSON.stringify({error:String(e),stack:e.stack},null,2));console.error(e);if(browser)await browser.close();process.exitCode=1});
