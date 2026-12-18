// Usage: node scripts/check_report.js <evaluation-dir>; browser paths are local QA tools.
const {chromium}=require('/tmp/navigation-report-browser/node_modules/playwright');
const fs=require('fs'),path=require('path'),assert=require('assert/strict'),crypto=require('crypto');
(async()=>{
 const run=path.resolve(process.argv[2]);
 const summaryPath=fs.existsSync(path.join(run,'summary.json'))?'summary.json':'validation_summary.json';
 const summary=JSON.parse(fs.readFileSync(path.join(run,summaryPath),'utf8'));
 const records=summary.results??summary.metrics;
 const isV6=fs.existsSync(path.join(run,'manifest.json'))&&JSON.parse(fs.readFileSync(path.join(run,'manifest.json'),'utf8')).implementation==='our_method_rgb_v6';
 const detached=fs.mkdtempSync('/tmp/our-method-report-');
 fs.copyFileSync(path.join(run,'index.html'),path.join(detached,'index.html'));
 const source='file://'+detached+'/index.html',errors=[],externalRequests=[];
 const browser=await chromium.launch({executablePath:'/tmp/navigation-report-chrome/chrome-linux64/chrome',headless:true,args:['--no-sandbox','--disable-dev-shm-usage']});
 try{
  const page=await browser.newPage({viewport:{width:1400,height:1000}});
  page.on('pageerror',error=>errors.push(String(error)));
  page.on('console',message=>{if(message.type()==='error')errors.push(message.text())});
  page.on('request',request=>{const u=request.url();if(u!==source&&!u.startsWith('data:')&&!u.startsWith('blob:'))externalRequests.push(u)});
  await page.goto(source,{waitUntil:'load',timeout:60000});
  assert.equal(await page.locator('video').count(),records.length);
  const media=[];
  for(let i=0;i<records.length;i++){
   await page.evaluate(i=>{const v=document.querySelectorAll('video')[i];v.preload='auto';v.load()},i);
   await page.waitForFunction(i=>document.querySelectorAll('video')[i].readyState>=2,i,{timeout:20000});
   const item=await page.evaluate(async i=>{
    const v=document.querySelectorAll('video')[i],bytes=await(await fetch(v.src)).arrayBuffer();
    const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),x=>x.toString(16).padStart(2,'0')).join('');
    const seekTarget=Math.min(5,v.duration/2);v.currentTime=seekTarget;
    return {embedded:v.src.startsWith('data:video/mp4;base64,'),sha256:hash,bytes:bytes.byteLength,duration:v.duration,width:v.videoWidth,height:v.videoHeight,seekTarget,error:v.error?.message??null};
   },i);
   const original=isV6?path.join(run,'episodes',records[i].id,'v6_dashboard.mp4'):
    records[i].evaluation?path.join(run,'..',records[i].evaluation,'episodes',records[i].id,'front_rgb.mp4'):path.join(run,'episodes',records[i].id,'front_rgb.mp4');
   assert.equal(item.sha256,crypto.createHash('sha256').update(fs.readFileSync(original)).digest('hex'));
   assert(item.embedded&&item.width===(isV6?1280:640)&&item.height===(isV6?528:480)&&!item.error);
   await page.waitForFunction(i=>!document.querySelectorAll('video')[i].seeking,i);
   await page.evaluate(i=>document.querySelectorAll('video')[i].play(),i);
   await page.waitForTimeout(350);
   item.playingTime=await page.evaluate(i=>{const v=document.querySelectorAll('video')[i];v.pause();return v.currentTime},i);
   assert(item.playingTime>item.seekTarget+.1);media.push(item);
  }
  // Force lazy images into view before checking decoding.
  const images=page.locator('img');
  for(let i=0;i<await images.count();i++)await images.nth(i).scrollIntoViewIfNeeded();
  await page.waitForFunction(()=>[...document.querySelectorAll('img')].every(i=>i.complete&&i.naturalWidth>0));
  assert(await page.evaluate(()=>[...document.querySelectorAll('img')].every(i=>i.src.startsWith('data:image/'))));
  await page.evaluate(()=>window.scrollTo(0,0));
  await page.screenshot({path:path.join(run,'browser_overview.png')});
  await page.setViewportSize({width:390,height:844});
  const overflow=await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth);assert.equal(overflow,false);
  assert.deepEqual(errors,[]);assert.deepEqual(externalRequests,[]);
  const downloads=await page.locator('a[download]').evaluateAll(links=>links.map(a=>({name:a.download,uri:a.href})));
  if(downloads.length){
   assert.equal(downloads.length,records.length*(isV6?6:2));
   for(const item of downloads){
    const row=records.find(r=>item.name.startsWith(r.id+'_'));assert(row);
    const filename=isV6?item.name.slice(row.id.length+1):item.name.endsWith('_aligned_comparison.csv')?'aligned_comparison.csv':'trajectory.csv';
    assert(item.uri.startsWith(filename.endsWith('.mp4')?'data:video/mp4;base64,':'data:text/csv;base64,'));
    const bytes=Buffer.from(item.uri.split(',')[1],'base64');
    assert(bytes.equals(fs.readFileSync(path.join(run,'episodes',row.id,filename))));
   }
  }
  const receipt={passed:true,standaloneHTML:source,htmlBytes:fs.statSync(path.join(run,'index.html')).size,embeddedVideos:records.length,embeddedImages:await images.count(),embeddedTrajectoryCSVs:downloads.filter(x=>x.name.endsWith('.csv')).length,embeddedPanelDownloads:downloads.filter(x=>x.name.endsWith('.mp4')).length,embeddedCSVsMatchOriginals:true,videoBytesMatchOriginals:true,playbackAndSeekVerified:true,mobileOverflow:overflow,errors,externalRequests,media};
  fs.writeFileSync(path.join(run,'browser_validation.json'),JSON.stringify(receipt,null,2)+'\n');
  console.log(JSON.stringify({passed:true,run,videos:media.length,images:receipt.embeddedImages}));
 }finally{await browser.close()}
})().catch(error=>{console.error(error);process.exit(1)});
