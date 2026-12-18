const { chromium } = require('/tmp/navigation-sim62-report-browser/node_modules/playwright');
const fs = require('fs');
const path = require('path');
const { pathToFileURL } = require('url');
(async () => {
  const dir=__dirname;
  const browser=await chromium.launch({headless:true,executablePath:'/home/data/huangyehua/.cache/ms-playwright/chromium-1140/chrome-linux/chrome',args:['--no-sandbox']});
  const results=[];
  for (const [label,width,height] of [['desktop',1440,1000],['mobile',390,844]]) {
    const context=await browser.newContext({viewport:{width,height},offline:true});
    const page=await context.newPage();const errors=[];
    page.on('pageerror',e=>errors.push(String(e)));
    await page.goto(pathToFileURL(path.join(dir,'index.html')).href);
    await page.waitForFunction(()=>[...document.images].every(i=>i.complete&&i.naturalWidth>0));
    const state=await page.evaluate(()=>({title:document.title,images:document.images.length,embedded:[...document.images].every(i=>i.src.startsWith('data:')),rows:document.querySelectorAll('#issues tbody tr').length,
      overflow:document.documentElement.scrollWidth>innerWidth+1,text:document.body.innerText,links:[...document.querySelectorAll('a')].map(a=>a.getAttribute('href'))}));
    if(errors.length||state.overflow||state.rows!==6||state.images!==2||!state.embedded||!state.text.includes('2434 / 2434')||!state.text.includes('尚未验证'))throw Error(JSON.stringify({state,errors}));
    for (const href of state.links) if(!['delivery_receipt.json','browser_validation.json'].includes(href)&&!fs.existsSync(path.resolve(dir,href)))throw Error('Missing report link: '+href);
    await page.locator('summary').click();
    if(!await page.locator('details').evaluate(e=>e.open))throw Error('Details failed to open');
    await page.screenshot({path:path.join(dir,`report_${label}.png`),fullPage:true});
    results.push({label,width,height,passed:true,offline:true,overflow:false,rows:state.rows,embedded_images:state.images,page_errors:errors});
    await context.close();
  }
  await browser.close();fs.writeFileSync(path.join(dir,'browser_validation.json'),JSON.stringify({passed:true,results},null,2)+'\n');
  process.stdout.write(JSON.stringify({passed:true,viewports:results.length})+'\n');
})().catch(e=>{console.error(e);process.exit(1)});
