const {chromium}=require('/tmp/navigation-sim62-report-browser/node_modules/playwright');
const fs=require('fs'),path=require('path'),{pathToFileURL}=require('url');
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:'/home/data/huangyehua/.cache/ms-playwright/chromium-1140/chrome-linux/chrome',args:['--no-sandbox']});
 const results=[];
 for(const [label,width,height] of [['desktop',1440,1000],['mobile',390,844]]){
  const context=await browser.newContext({viewport:{width,height},offline:true});const page=await context.newPage(),errors=[];
  page.on('pageerror',e=>errors.push(String(e)));await page.goto(pathToFileURL(path.join(__dirname,'index.html')).href);
  await page.waitForFunction(()=>[...document.images].every(i=>i.complete&&i.naturalWidth>0));
  const state=await page.evaluate(()=>({overflow:document.documentElement.scrollWidth>innerWidth+1,images:document.images.length,embedded:[...document.images].every(i=>i.src.startsWith('data:')),text:document.body.innerText,rows:document.querySelectorAll('#changes tbody tr').length,links:[...document.querySelectorAll('a')].map(a=>a.getAttribute('href'))}));
  if(state.overflow||state.images!==2||!state.embedded||state.rows!==4||!state.text.includes('2497 / 2497')||!state.text.includes('尚未执行'))throw Error(JSON.stringify(state));
  for(const href of state.links)if(!['browser_validation.json','delivery_receipt.json'].includes(href)&&!fs.existsSync(path.resolve(__dirname,href)))throw Error('Missing '+href);
  await page.locator('#show1005').click();if(!await page.locator('#route1005').isVisible()||await page.locator('#route975').isVisible())throw Error('Route switch failed');
  await page.locator('#route1005').screenshot({path:path.join(__dirname,`route_${label}.png`)});
  const video=page.locator('#oldVideo');await video.scrollIntoViewIfNeeded();
  await video.evaluate(async v=>{v.muted=true;v.playbackRate=8;await v.play();});
  await page.waitForFunction(()=>document.getElementById('oldVideo').ended,{},{timeout:30000});
  const playback=await video.evaluate(v=>({duration:v.duration,currentTime:v.currentTime,width:v.videoWidth,height:v.videoHeight,ended:v.ended,embedded:v.src.startsWith('data:')}));
  if(!playback.ended||!playback.embedded||playback.width!==960||playback.height!==360||Math.abs(playback.duration-106.2)>.2)throw Error(JSON.stringify(playback));
  await video.evaluate(v=>{v.currentTime=105.9;});await page.waitForFunction(()=>{let v=document.getElementById('oldVideo');return !v.seeking&&v.currentTime>105.8;});
  await video.screenshot({path:path.join(__dirname,`video_${label}.png`)});
  await page.locator('summary').click();if(!await page.locator('details').evaluate(e=>e.open))throw Error('Details failed');
  await page.screenshot({path:path.join(__dirname,`report_${label}.png`),fullPage:true});
  if(errors.length)throw Error(JSON.stringify(errors));results.push({label,width,height,passed:true,offline:true,overflow:false,interactive_route_switch:true,embedded_images:state.images,playback,tail_seek:true,page_errors:errors});
  await context.close();
 }
 await browser.close();fs.writeFileSync(path.join(__dirname,'browser_validation.json'),JSON.stringify({passed:true,results},null,2)+'\n');process.stdout.write(JSON.stringify({passed:true,viewports:results.length})+'\n');
})().catch(e=>{console.error(e);process.exit(1)});
