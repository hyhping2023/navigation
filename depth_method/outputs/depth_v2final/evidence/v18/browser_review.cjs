const {chromium}=require('/tmp/navigation-report-browser/node_modules/playwright');
const fs=require('fs'),path=require('path');
(async()=>{
 const browser=await chromium.launch({executablePath:'/tmp/navigation-report-chrome/chrome-linux64/chrome',headless:true,args:['--no-sandbox','--disable-gpu','--disable-dev-shm-usage','--allow-file-access-from-files']});
 const page=await browser.newPage({viewport:{width:1440,height:1100}}),errors=[],checks=[];
 page.on('pageerror',e=>errors.push(String(e)));page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
 const state=()=>page.evaluate(()=>{const r=window.__embeddedReview,c=document.getElementById('cloud'),p=c.getContext('2d').getImageData(0,0,c.width,c.height).data;let red=0,orange=0;for(let i=0;i<p.length;i+=4){if(p[i]===255&&p[i+1]===104&&p[i+2]===104)red++;if(p[i]===255&&p[i+1]===179&&p[i+2]===107)orange++}const tracked=r.cloud?.tracked!==false;return {...r.stats,tracked,redPixels:red,orangePixels:orange,highlightPixels:tracked?red:orange,mode:document.getElementById('cloudMode').value,source:r.cloud?.sequence,map:r.snapshot?.sequence,stamp:document.getElementById('cloudStamp').textContent}});
 try{
  await page.goto('file://'+path.join(__dirname,'Staged_Approach_Report.html'));
  await page.waitForFunction(()=>window.__embeddedReview?.data&&document.getElementById('video').readyState>=2,null,{timeout:60000});
  if(await page.locator('#cloudMode').inputValue()!=='slices')throw Error('Obstacle-only is not the default');
  const manifest=await page.evaluate(()=>window.__embeddedReview.manifest);
  if(manifest.length!==3)throw Error('Expected three predeclared trials of one case');
  const groups=await page.locator('#group option').evaluateAll(xs=>xs.map(x=>({value:x.value,label:x.textContent})));
  if(groups.length!==2||!groups[1].label.includes('3次重复'))throw Error('Coverage group labels incorrect: '+JSON.stringify(groups));
  for(const item of manifest){
   await page.evaluate(i=>window.__embeddedReview.setCase(i),item.index);
   await page.waitForFunction(i=>window.__embeddedReview.active===i&&document.getElementById('video').readyState>=2,item.index,{timeout:60000});
   const videoChecks=[];
   for(const target of [0.1,item.sim_seconds*.5,Math.max(.1,item.sim_seconds-.2)]){
    await page.evaluate(t=>window.__embeddedReview.seek(t),target);
    await page.waitForFunction(t=>Math.abs(document.getElementById('video').currentTime-t)<.15&&document.getElementById('video').readyState>=2,target,{timeout:60000});
    videoChecks.push(await page.evaluate(()=>{const v=document.getElementById('video');return {time:v.currentTime,duration:v.duration,width:v.videoWidth,height:v.videoHeight,error:v.error}}));
   }
   await page.evaluate(()=>window.__embeddedReview.seek(1));
   await page.locator('#video').evaluate(v=>v.play());await page.waitForTimeout(550);
   const playback=await page.locator('#video').evaluate(v=>{v.pause();return v.currentTime});
   if(playback<=1.1||videoChecks.some(v=>v.error||!v.width))throw Error('Embedded movie did not decode/play');
   await page.locator('#cameraView').uncheck();await page.locator('#cloudMode').selectOption('slices');await page.locator('#obstaclePoints').check();await page.locator('#rays').uncheck();
   await page.evaluate(t=>window.__embeddedReview.seek(t),item.sim_seconds);
   await page.waitForFunction(t=>Math.abs(window.__embeddedReview.now-t)<.15&&Math.abs(document.getElementById('video').currentTime-t)<.15,item.sim_seconds,{timeout:60000});
   await page.waitForTimeout(150);
   const only=await state();if(!only.tracked&&!only.stamp.includes('未融合地图'))throw Error('Unlocalized frame incorrectly presented as SLAM map');if(!only.obstaclePoints||only.backgroundPoints!==0||only.highlightPixels<50||only.source>only.map)throw Error(JSON.stringify(only));
   await page.locator('#cloud').locator('..').screenshot({path:path.join(__dirname,item.name+'_obstacles.png')});
   await page.locator('#obstaclePoints').uncheck();const plain=await state();if(plain.highlightPixels>=only.highlightPixels)throw Error('Highlight toggle has no effect');
   await page.locator('#obstaclePoints').check();await page.locator('#cloudMode').selectOption('history');const context=await state();if(!context.obstaclePoints||!context.backgroundPoints||context.highlightPixels<50)throw Error(JSON.stringify(context));
   await page.locator('#cloud').locator('..').screenshot({path:path.join(__dirname,item.name+'_context.png')});
   
   await page.locator('#topView').click();
   const orientation=await page.evaluate(()=>{const q=window.__embeddedReview.snapshot.pose,p=window.__cloudProjection,o=p([q[0],q[1],0]),x=p([q[0]+.5,q[1],0]),y=p([q[0],q[1]+.5,0]);return {origin:o,x,y,xRight:x[0]>o[0],yUp:y[1]<o[1]}});
   if(!orientation.xRight||!orientation.yUp)throw Error('Top-down handedness incorrect');
   await page.locator('#cloud').locator('..').screenshot({path:path.join(__dirname,item.name+'_top.png')});
   await page.locator('#cameraView').check();
   await page.waitForFunction(()=>window.__embeddedReview.stats.cameraImageLoaded===true);
   const camera=await state();if(!camera.cameraView||camera.cameraSource!==camera.source||camera.highlightPixels<50)throw Error(JSON.stringify(camera));
   await page.locator('#cloud').locator('..').screenshot({path:path.join(__dirname,item.name+'_camera.png')});
   const projectionChecks=await page.evaluate(()=>{const cam=window.__embeddedReview.data.clouds.rgb_camera_view,m=cam.optical_from_base;const base=o=>m[0].slice(0,3).map((_,i)=>m[0][i]*(o[0]-m[0][3])+m[1][i]*(o[1]-m[1][3])+m[2][i]*(o[2]-m[2][3]));return [[-.2,0,1],[.2,0,1],[0,-.2,1],[0,.2,1]].map(o=>window.__projectRGBPoint(base(o),cam))});
   if(!(projectionChecks[0][0]<projectionChecks[1][0]&&projectionChecks[2][1]<projectionChecks[3][1]))throw Error('Camera projection reverses optical axes');
   await page.locator('#cameraBackground').uncheck();
   await page.locator('#cloud').locator('..').screenshot({path:path.join(__dirname,item.name+'_camera_points.png')});
   await page.locator('#cameraBackground').check();await page.locator('#resetView').click();
   if(await page.locator('#cloudMode').isDisabled())throw Error('Camera mode did not restore controls');
   
   await page.locator('#cloudMode').selectOption('current');
const current=await state();if(!current.obstaclePoints||current.source>current.map)throw Error(JSON.stringify(current));
   await page.evaluate(()=>window.__embeddedReview.seek(1));await page.waitForTimeout(150);const early=await state();if(early.source>early.map)throw Error('Future source visible');
      const motion=await page.evaluate(()=>{window.__transitReview.draw();return {rows:window.__embeddedReview.data.transit_trace.length,text:document.getElementById('transitState').textContent,source:window.__embeddedReview.data.summary.native_source_case}});
   if(!motion.rows||!motion.text.includes('status')||!motion.source.includes('depth_v2_arrival_region_20261106_v18'))throw Error('Actual motion provenance missing');
   const stagingTime=await page.evaluate(()=>window.__embeddedReview.data.snapshots.findLast(s=>s.stage===2&&s.task?.staging_pose_se2)?.time_s);
   let staging={available:false,reason:'No recorded stage-two staging pose in this case'};
   if(stagingTime!==undefined){
   await page.evaluate(t=>window.__embeddedReview.seek(t),stagingTime);await page.waitForTimeout(200);
   staging=await page.evaluate(()=>{const r=window.__embeddedReview,c=document.getElementById('base'),p=c.getContext('2d').getImageData(0,0,c.width,c.height).data;let pink=0;for(let i=0;i<p.length;i+=4)if(p[i]===240&&p[i+1]===108&&p[i+2]===155)pink++;return {sequence:r.snapshot.sequence,stage:r.snapshot.stage,goal:r.snapshot.task.staging_pose_se2,pink}});
   if(staging.stage!==2||!staging.goal||staging.pink<8)throw Error('Staging marker not rendered on actual map: '+JSON.stringify(staging));
   await page.locator('#base').locator('..').screenshot({path:path.join(__dirname,item.name+'_staging_map.png')});
   }
   const landmark=await page.evaluate(()=>window.__embeddedReview.data.semantics.findLast(s=>s.counts.identity_landmarks>0));
   if(landmark){
    await page.evaluate(t=>window.__embeddedReview.seek(t),landmark.time_s);
    await page.waitForFunction(q=>document.getElementById('semantic').dataset.sequence===String(q)&&document.getElementById('semantic').complete,landmark.sequence);
    if(!(await page.locator('#semanticStamp').innerText()).includes('独立部件'))throw Error('Separate component source missing');
    await page.locator('#semantic').locator('..').screenshot({path:path.join(__dirname,item.name+'_semantic_landmark.png')});
   }
   checks.push({case:item.name,only,plain,context,current,early,orientation,camera,projectionChecks,videoChecks,playback,motion,staging,landmarkSource:landmark?.sequence});
  }
  await page.setViewportSize({width:390,height:844});await page.waitForTimeout(200);
  if(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth+1))throw Error('Mobile overflow');
  if(errors.length)throw Error(errors.join('\n'));
  fs.writeFileSync(path.join(__dirname,'browser_validation.json'),JSON.stringify({passed:true,cases:checks,errors,mobile_width:390,navigation_rerun:false},null,2));
  console.log(JSON.stringify({passed:true,cases:checks.length,obstacle_points:checks.filter(c=>c.only).map(c=>c.only.obstaclePoints)}));
 }finally{await browser.close()}
})().catch(e=>{fs.writeFileSync(path.join(__dirname,'browser_failure_'+Date.now()+'.json'),JSON.stringify({passed:false,error:String(e)},null,2));console.error(e);process.exitCode=1});
