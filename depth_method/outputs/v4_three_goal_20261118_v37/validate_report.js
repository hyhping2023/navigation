const {chromium}=require('/tmp/navigation-sim62-report-browser/node_modules/playwright');
const fs=require('fs'),path=require('path'),crypto=require('crypto'),{pathToFileURL}=require('url');
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:'/home/data/huangyehua/.cache/ms-playwright/chromium-1140/chrome-linux/chrome',args:['--no-sandbox']});
 const reportPath=process.argv[2]||path.join(__dirname,'index.html');
 const prefix=path.basename(reportPath,'.html');
 const receipt=JSON.parse(fs.readFileSync(path.join(__dirname,'report_content_receipt.json')));
 const initialHash=crypto.createHash('sha256').update(fs.readFileSync(reportPath)).digest('hex');
 const results=[];
 for(const [label,width,height] of [['desktop',1440,1000],['mobile',390,844]]){
  const context=await browser.newContext({viewport:{width,height},offline:true});
  const page=await context.newPage(),errors=[],network=[];
  page.on('pageerror',e=>errors.push(String(e)));
  page.on('request',r=>{if(/^https?:/.test(r.url()))network.push(r.url());});
  await page.goto(pathToFileURL(reportPath).href);
  await page.waitForFunction(()=>[...document.images].every(i=>i.complete&&i.naturalWidth>0));
  const state=await page.evaluate(()=>({overflow:document.documentElement.scrollWidth>innerWidth+1,
   images:document.images.length,embedded:[...document.images].every(i=>i.src.startsWith('data:')),
   text:document.body.innerText}));
  if(state.overflow||state.images!==receipt.image_count||!state.embedded||!state.text.includes('实际'))throw Error(JSON.stringify(state));
  await page.screenshot({path:path.join(__dirname,`${prefix}_${label}.png`),fullPage:false});
  const video=page.locator('video');await video.scrollIntoViewIfNeeded();
  await video.evaluate(async v=>{v.muted=true;v.playbackRate=8;await v.play();});
  await page.waitForFunction(()=>document.querySelector('video').ended,null,{timeout:60000});
  const playback=await video.evaluate(v=>({duration:v.duration,currentTime:v.currentTime,width:v.videoWidth,height:v.videoHeight,ended:v.ended,embedded:v.src.startsWith('data:')}));
  if(!playback.ended||!playback.embedded||playback.width!==960||playback.height!==360||playback.duration<=0)throw Error(JSON.stringify(playback));
  await video.evaluate(v=>{v.currentTime=Math.max(0,v.duration-.4);});
  await page.waitForFunction(()=>{let v=document.querySelector('video');return !v.seeking&&v.currentTime>v.duration-.5;});
  await page.screenshot({path:path.join(__dirname,`${prefix}_video_${label}.png`),fullPage:false});
  await page.locator('summary').first().click();
  if(!await page.locator('details').first().evaluate(e=>e.open))throw Error('Details did not open');
  if(errors.length||network.length)throw Error(JSON.stringify({errors,network}));
  results.push({label,width,height,passed:true,offline:true,overflow:false,images:state.images,playback,tail_seek:true,page_errors:errors,external_requests:network});
  await context.close();
 }
 await browser.close();
 const hash=crypto.createHash('sha256').update(fs.readFileSync(reportPath)).digest('hex');
 if(hash!==initialHash)throw Error('HTML changed during browser verification');
 fs.writeFileSync(path.join(__dirname,'browser_validation.json'),JSON.stringify({passed:true,html_sha256:hash,results},null,2)+'\n');
 process.stdout.write(JSON.stringify({passed:true,viewports:results.length})+'\n');
})().catch(e=>{console.error(e);process.exit(1)});
