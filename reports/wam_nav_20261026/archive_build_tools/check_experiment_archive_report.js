const {chromium} = require('/tmp/navigation-report-browser/node_modules/playwright');
const fs = require('fs');
const path = require('path');
const {fileURLToPath, pathToFileURL} = require('url');
const assert = require('assert');
const base='/home/data/huangyehua/navigation/reports/wam_nav_20261026';
const target=path.join(base,'WAM_Nav_Experiment_Report.html');
(async()=>{
  const browser=await chromium.launch({headless:true,executablePath:'/tmp/navigation-report-chrome/chrome-linux64/chrome',args:['--no-sandbox','--allow-file-access-from-files']});
  const ctx=await browser.newContext({viewport:{width:1440,height:1000},acceptDownloads:true});
  const errors=[], external=[];
  await ctx.route(/^https?:/,route=>{external.push(route.request().url());route.abort();});
  const page=await ctx.newPage();page.on('pageerror',e=>errors.push(e.message));
  await page.goto(pathToFileURL(target).href);
  assert.equal(await page.locator('section').count(),17);
  assert.equal(await page.locator('#trial-table tbody tr').count(),57);
  const counts={'RGB 2400步':3,'RGB 补录后':3,'雷达 R1':6,'雷达 R2':6,'雷达 R3':15,'雷达 R4':12,'末端精调':12};
  for (const [stage,n] of Object.entries(counts)){
    await page.selectOption('#stage-filter',stage);
    assert.equal(await page.locator('#trial-table tbody tr').count(),n);
  }
  await page.selectOption('#stage-filter','all');
  await page.selectOption('#outcome-filter','collision');assert.equal(await page.locator('#trial-table tbody tr').count(),38);
  await page.selectOption('#outcome-filter','success');assert.equal(await page.locator('#trial-table tbody tr').count(),1);
  await page.selectOption('#outcome-filter','all');
  const dlPromise=page.waitForEvent('download');await page.locator('#download-data').click();const dl=await dlPromise;
  const downloaded=path.join(base,'download_validation.json');await dl.saveAs(downloaded);
  assert.deepStrictEqual(JSON.parse(fs.readFileSync(downloaded,'utf8')),JSON.parse(fs.readFileSync(path.join(base,'report_data.json'),'utf8')));
  fs.unlinkSync(downloaded);
  const localLinks=await page.locator('a[href]').evaluateAll(xs=>xs.map(x=>x.href).filter(x=>x.startsWith('file:')));
  const invalid=localLinks.filter(x=>!fs.existsSync(fileURLToPath(new URL(x))));assert.deepStrictEqual(invalid,[]);
  const history=localLinks.filter(x=>x.includes('/history/'));assert.equal(history.length,15);
  const horizontal=async()=>page.evaluate(()=>({scroll:document.documentElement.scrollWidth,width:innerWidth}));
  const desktop=await horizontal();assert(desktop.scroll<=desktop.width);
  await page.screenshot({path:path.join(base,'report_desktop.png')});
  await page.setViewportSize({width:390,height:844});await page.goto(pathToFileURL(target).href);
  const mobile=await horizontal();assert(mobile.scroll<=mobile.width);
  await page.screenshot({path:path.join(base,'report_mobile.png')});
  await page.selectOption('#stage-filter','末端精调');await page.selectOption('#outcome-filter','success');
  assert.equal(await page.locator('#trial-table tbody tr').count(),1);
  // An archived video report must work after removing the raw experiment tree.
  const fine=history.find(x=>x.includes('Kitchen_Fine_Alignment_Pilot.html'));await page.goto(fine);
  await page.waitForTimeout(250);
  const videos=await page.locator('video').count();assert(videos>0);
  const decoded=await page.locator('video').first().evaluate(async v=>{
    v.muted=true;v.load();await new Promise((resolve,reject)=>{if(v.readyState>=2)return resolve();v.addEventListener('loadeddata',resolve,{once:true});v.addEventListener('error',()=>reject(new Error('video decode failed')),{once:true});setTimeout(()=>reject(new Error('video timeout')),15000)});
    v.currentTime=Math.min(.3,v.duration/2);return {width:v.videoWidth,height:v.videoHeight,duration:v.duration};
  });assert(decoded.width>0&&decoded.height>0&&decoded.duration>0);
  assert.deepStrictEqual(errors,[]);assert.deepStrictEqual(external,[]);
  const result={passed:true,sections:17,valid_executions:57,navigation_executions:45,collision_filter_count:38,success_filter_count:1,stage_counts:counts,local_links:localLinks.length,historical_reports:15,json_download_matches:true,desktop,mobile,archived_video:decoded,script_errors:errors,external_requests:external};
  fs.writeFileSync(path.join(base,'report_browser_validation.json'),JSON.stringify(result,null,2)+'\n');
  console.log(JSON.stringify(result));await browser.close();
})().catch(e=>{console.error(e);process.exit(1)});
