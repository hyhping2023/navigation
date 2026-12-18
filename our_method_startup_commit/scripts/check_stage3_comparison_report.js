const {chromium}=require('/tmp/navigation-report-browser/node_modules/playwright');
const fs=require('fs'),path=require('path'),os=require('os'),assert=require('assert/strict'),crypto=require('crypto');
(async()=>{
 const root=path.resolve(process.argv[2]),source=path.join(root,'Stage3_Controller_Comparison.html');
 const temp=fs.mkdtempSync(path.join(os.tmpdir(),'stage3-comparison-')),copy=path.join(temp,'report.html');fs.copyFileSync(source,copy);
 const url='file://'+copy,errors=[],requests=[],checks=[],media=[];
 const browser=await chromium.launch({executablePath:'/tmp/navigation-report-chrome/chrome-linux64/chrome',headless:true,args:['--no-sandbox','--disable-dev-shm-usage']});
 try{
  const page=await browser.newPage({viewport:{width:1440,height:1050}});
  page.on('pageerror',e=>errors.push(String(e)));
  page.on('request',r=>{if(r.url()!==url&&!r.url().startsWith('data:')&&!r.url().startsWith('blob:'))requests.push(r.url())});
  await page.goto(url,{waitUntil:'load',timeout:60000});await page.waitForFunction(()=>window.stage3Comparison);
  const expected=JSON.parse(fs.readFileSync(path.join(root,'comparison_data.json')));
  assert.deepEqual(await page.evaluate(()=>window.stage3Comparison.payload.data),expected);
  for(const row of expected.cases.filter(c=>c.stage3_reached)){
   await page.click('button[data-id="'+row.id+'"]');
   await page.waitForFunction(id=>window.stage3Comparison.current.id===id,row.id);
   for(const mode of ['original','servo','servo_mpc']){
    await page.waitForFunction(id=>{const v=document.getElementById(id);return v.readyState>=2&&!v.seeking},'v_'+mode);
    const metadata=await page.locator('#v_'+mode).evaluate(v=>({width:v.videoWidth,height:v.videoHeight,duration:v.duration,embedded:v.src.startsWith('data:video/mp4;base64,')}));
    assert.equal(metadata.width,640);assert.equal(metadata.height,480);assert(metadata.embedded);
    assert(Math.abs(metadata.duration-row.trials[mode].frames/10)<.03);
    media.push({case:row.id,mode,...metadata});
   }
   assert.equal(await page.locator('#cards video').count(),3);
   assert((await page.locator('#metrics').innerText()).includes(row.trials.original.centerline_cm.toFixed(2)));
   await page.click('#reset');assert.equal(await page.evaluate(()=>window.stage3Comparison.time),0);
   await page.locator('#seek').evaluate(e=>{e.value='.5';e.dispatchEvent(new Event('input',{bubbles:true}))});
   assert(Math.abs(await page.evaluate(()=>window.stage3Comparison.time)-.5)<.01);
   await page.click('#end');assert(await page.evaluate(()=>window.stage3Comparison.time>0));
   checks.push({case:row.id,metrics_match:true,shared_reference:row.new_modes_same_reference,shared_controls:true});
  }
  if(media.length){
   await page.click('#reset');await page.click('#play');await page.waitForTimeout(450);
   assert(await page.evaluate(()=>window.stage3Comparison.time>.15));await page.click('#play');
   await page.click('#end');await page.waitForTimeout(200);
  }
  const dlPromise=page.waitForEvent('download');await page.click('#download');const download=await dlPromise;
  assert.deepEqual(JSON.parse(fs.readFileSync(await download.path(),'utf8')),expected);
  const desktopOverflow=await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth);
  await page.screenshot({path:path.join(root,'comparison_desktop.png'),fullPage:true});
  await page.setViewportSize({width:390,height:844});await page.waitForTimeout(100);
  const mobileOverflow=await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth);
  await page.screenshot({path:path.join(root,'comparison_mobile.png'),fullPage:true});
  assert(!desktopOverflow&&!mobileOverflow);assert.deepEqual(errors,[]);assert.deepEqual(requests,[]);
  const receipt={passed:true,detached_single_file:true,media,checks,desktopOverflow,mobileOverflow,errors,externalRequests:requests,
   report_sha256:crypto.createHash('sha256').update(fs.readFileSync(source)).digest('hex')};
  fs.writeFileSync(path.join(root,'browser_validation.json'),JSON.stringify(receipt,null,2));
  console.log(JSON.stringify({passed:true,cases:checks.length,videos:media.length,desktopOverflow,mobileOverflow}));
 }finally{await browser.close();fs.rmSync(temp,{recursive:true,force:true})}
})().catch(e=>{console.error(e);process.exit(1)});
