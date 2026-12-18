const {chromium}=require('/tmp/navigation-report-browser/node_modules/playwright');
const fs=require('fs'),path=require('path'),os=require('os'),assert=require('assert/strict'),crypto=require('crypto');
(async()=>{
 const root=path.resolve(__dirname),src=path.join(root,'Goal_Definition_Audit.html');
 const temp=fs.mkdtempSync(path.join(os.tmpdir(),'goal-definition-audit-'));
 const copy=path.join(temp,'report.html');fs.copyFileSync(src,copy);
 const url='file://'+copy,errors=[],requests=[];
 const browser=await chromium.launch({executablePath:'/tmp/navigation-report-chrome/chrome-linux64/chrome',headless:true,args:['--no-sandbox','--disable-dev-shm-usage']});
 try{
  const page=await browser.newPage({viewport:{width:1440,height:1050}});
  page.on('pageerror',e=>errors.push(String(e)));
  page.on('request',r=>{if(r.url()!==url&&!r.url().startsWith('data:'))requests.push(r.url())});
  await page.goto(url,{waitUntil:'load'});
  assert.equal(await page.locator('tbody tr').count(),6);
  assert(await page.locator('img').evaluate(e=>e.complete&&e.naturalWidth>1000));
  assert((await page.locator('body').innerText()).includes('没有改旧 GT'));
  const desktopOverflow=await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth);
  await page.screenshot({path:path.join(root,'audit_desktop.png'),fullPage:true});
  await page.setViewportSize({width:390,height:844});
  const mobileOverflow=await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth);
  await page.screenshot({path:path.join(root,'audit_mobile.png'),fullPage:true});
  assert(!desktopOverflow&&!mobileOverflow);assert.deepEqual(errors,[]);assert.deepEqual(requests,[]);
  const receipt={passed:true,detached_single_file:true,cases:6,new_experiments:0,desktopOverflow,mobileOverflow,
   report_sha256:crypto.createHash('sha256').update(fs.readFileSync(src)).digest('hex'),errors,externalRequests:requests};
  fs.writeFileSync(path.join(root,'browser_validation.json'),JSON.stringify(receipt,null,2));
  console.log(JSON.stringify(receipt));
 }finally{await browser.close();fs.rmSync(temp,{recursive:true,force:true})}
})().catch(e=>{console.error(e);process.exit(1)});
