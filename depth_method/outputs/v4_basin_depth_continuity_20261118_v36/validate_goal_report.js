const {chromium}=require('/tmp/navigation-sim62-report-browser/node_modules/playwright');
const fs=require('fs'),path=require('path'),crypto=require('crypto'),{pathToFileURL}=require('url');
(async()=>{
 const file=path.join(__dirname,'index.html');const receipt=JSON.parse(fs.readFileSync(path.join(__dirname,'goal_report_content_receipt.json')));
 const hash=()=>crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');const before=hash();if(before!==receipt.html_sha256)throw Error('Content receipt mismatch');
 const browser=await chromium.launch({headless:true,executablePath:'/home/data/huangyehua/.cache/ms-playwright/chromium-1140/chrome-linux/chrome',args:['--no-sandbox']});const results=[];
 for(const [name,width,height] of [['desktop',1440,1000],['mobile',390,844]]){
  const context=await browser.newContext({viewport:{width,height},offline:true});const page=await context.newPage();const errors=[],network=[];
  page.on('pageerror',e=>errors.push(String(e)));page.on('request',r=>{if(/^https?:/.test(r.url()))network.push(r.url())});
  await page.goto(pathToFileURL(file).href);const state=await page.evaluate(()=>({overflow:document.documentElement.scrollWidth>innerWidth+1,videos:document.querySelectorAll('video').length,text:document.body.innerText}));
  if(state.overflow||state.videos!==receipt.embedded_complete_videos||!state.text.includes('局部3/3')||!state.text.includes('连续转移1/1'))throw Error(JSON.stringify(state));
  await page.screenshot({path:path.join(__dirname,`goal_${name}.png`)});const playbacks=[];
  for(let i=0;i<state.videos;i++){
   const video=page.locator('video').nth(i);await video.scrollIntoViewIfNeeded();await video.evaluate(async v=>{v.muted=true;v.playbackRate=8;await v.play()});
   await page.waitForFunction(index=>document.querySelectorAll('video')[index].ended,i,{timeout:45000});
   const playback=await video.evaluate(v=>({duration:v.duration,ended:v.ended,width:v.videoWidth,height:v.videoHeight,embedded:v.src.startsWith('data:video/webm;')}));
   if(!playback.ended||!playback.embedded||playback.width!==960||playback.height!==360||Math.abs(playback.duration-receipt.trial_evidence[i].video_duration_s)>.1)throw Error(JSON.stringify(playback));
   await video.evaluate(v=>{v.currentTime=v.duration-.4});await page.waitForFunction(index=>{const v=document.querySelectorAll('video')[index];return !v.seeking&&v.currentTime>v.duration-.5},i);
   playbacks.push(playback);process.stdout.write(JSON.stringify({viewport:name,video:i+1,complete_playback:true,tail_seek:true})+'\n');
  }
  await page.screenshot({path:path.join(__dirname,`goal_video_${name}.png`)});await page.locator('summary').first().click();if(!await page.locator('details').first().evaluate(e=>e.open))throw Error('Details did not open');
  if(errors.length||network.length)throw Error(JSON.stringify({errors,network}));results.push({name,width,height,overflow:false,offline:true,complete_videos:playbacks,errors,external_requests:network});await context.close();
 }
 await browser.close();if(hash()!==before)throw Error('HTML changed during validation');fs.writeFileSync(path.join(__dirname,'goal_browser_validation.json'),JSON.stringify({passed:true,html_sha256:before,results},null,2)+'\n');
})().catch(e=>{console.error(e);process.exit(1)});
