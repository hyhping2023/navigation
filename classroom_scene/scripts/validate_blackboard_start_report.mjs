import { createRequire } from 'node:module';
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { pathToFileURL } from 'node:url';
const require=createRequire('/tmp/navigation-report-browser/package.json');
const { chromium }=require('playwright');
const out=path.resolve(process.argv[2]);
const report=path.join(out,'index.html');
const browser=await chromium.launch({executablePath:'/tmp/navigation-report-chrome/chrome-linux64/chrome',headless:true,args:['--no-sandbox','--disable-dev-shm-usage']});
try {
  const context=await browser.newContext({viewport:{width:1360,height:1000},acceptDownloads:true});
  const page=await context.newPage();const errors=[],network=[];
  page.on('pageerror',e=>errors.push(String(e)));
  page.on('request',r=>{if(/^https?:/.test(r.url()))network.push(r.url());});
  await page.goto(pathToFileURL(report).href,{waitUntil:'load'});
  const count=await page.locator('#caseSelect option').count();
  if(count!==20)throw Error('Expected 20 tasks');
  const checked=[];
  for(let i=1;i<=20;i++){
    const id='kitchen20_'+String(i).padStart(2,'0');
    await page.selectOption('#caseSelect',id);
    await page.waitForFunction(()=>document.querySelector('#startPhoto').complete&&document.querySelector('#startPhoto').naturalWidth===1280);
    if(!(await page.locator('#caseHeading').textContent()).includes(id))throw Error('Case/photo mismatch');
    checked.push(id);
  }
  await page.selectOption('#filter','cold');
  if(await page.locator('#rows tr').count()!==8)throw Error('Cold task filter');
  await page.selectOption('#filter','transfer');
  if(await page.locator('#rows tr').count()!==12)throw Error('Transfer filter');
  await page.selectOption('#filter','all');
  await page.selectOption('#caseSelect','kitchen20_12');
  const [download]=await Promise.all([page.waitForEvent('download'),page.click('#download')]);
  const downloaded=JSON.parse(fs.readFileSync(await download.path(),'utf8'));
  if(downloaded.revision!=='scanned-kitchen20-v2'||downloaded.cases.length!==20)throw Error('Downloaded old suite');
  await page.locator('#showAll').uncheck();await page.locator('#showRadius').uncheck();
  await page.locator('#showAll').check();await page.locator('#showRadius').check();
  await page.screenshot({path:path.join(out,'report_desktop.png'),fullPage:true});
  await page.setViewportSize({width:390,height:844});
  if(await page.evaluate(()=>document.documentElement.scrollWidth>window.innerWidth))throw Error('Mobile overflow');
  await page.selectOption('#caseSelect','kitchen20_01');
  await page.screenshot({path:path.join(out,'report_mobile.png'),fullPage:true});
  if(errors.length||network.length)throw Error(JSON.stringify({errors,network}));
  const receipt={passed:true,report_sha256:crypto.createHash('sha256').update(fs.readFileSync(report)).digest('hex'),
    checked_cases:checked,embedded_new_start_photos:20,cold_filter:8,transfer_filter:12,
    new_suite_download_verified:true,mobile_width:390,mobile_overflow:false,page_errors:errors,
    external_network_requests:network,navigation_results_claimed:0};
  fs.writeFileSync(path.join(out,'browser_validation.json'),JSON.stringify(receipt,null,2)+'\n');
  process.stdout.write(JSON.stringify({passed:true,cases:20,externalRequests:0})+'\n');
} finally {await browser.close();}
