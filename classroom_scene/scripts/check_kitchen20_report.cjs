const {chromium}=require('/tmp/navigation-report-browser/node_modules/playwright');
const fs=require('fs');const path=require('path');
(async()=>{
 const root=path.resolve(__dirname,'../..'),out=path.join(root,'classroom_scene/evaluations/kitchen20_v1');
 const browser=await chromium.launch({executablePath:'/tmp/navigation-report-chrome/chrome-linux64/chrome',headless:true,args:['--no-sandbox','--disable-dev-shm-usage']});
 const page=await browser.newPage({viewport:{width:1400,height:1000}});const errors=[];page.on('pageerror',e=>errors.push(e.message));
 await page.goto('file://'+path.join(out,'index.html'));await page.waitForFunction(()=>document.querySelectorAll('#rows tr').length===20);
 for(let i=1;i<=20;i++){
  const id='kitchen20_'+String(i).padStart(2,'0');await page.selectOption('#caseSelect',id);
  await page.waitForFunction(id=>document.querySelector('#caseHeading').textContent.startsWith(id)&&document.querySelector('#startPhoto').complete&&document.querySelector('#startPhoto').naturalWidth===1280,id);
 }
 await page.selectOption('#filter','cold');if(await page.locator('#rows tr').count()!==8)throw Error('cold filter');
 await page.selectOption('#filter','transfer');if(await page.locator('#rows tr').count()!==12)throw Error('transfer filter');
 await page.locator('#rows tr').first().click();if(!await page.locator('#caseHeading').textContent().then(x=>x.startsWith('kitchen20_09')))throw Error('row selection');
 await page.locator('#rows tr').nth(1).focus();await page.keyboard.press('Enter');if(!await page.locator('#caseHeading').textContent().then(x=>x.startsWith('kitchen20_10')))throw Error('keyboard selection');
 await page.selectOption('#caseSelect','kitchen20_20');await page.click('#next');if(!await page.locator('#caseHeading').textContent().then(x=>x.startsWith('kitchen20_01')))throw Error('next wrap');
 await page.click('#prev');if(!await page.locator('#caseHeading').textContent().then(x=>x.startsWith('kitchen20_20')))throw Error('prev wrap');
 await page.uncheck('#showAll');await page.uncheck('#showRadius');await page.check('#showAll');await page.check('#showRadius');
 const downloadPromise=page.waitForEvent('download');await page.click('#download');const download=await downloadPromise;const data=JSON.parse(fs.readFileSync(await download.path(),'utf8'));if(data.cases.length!==20)throw Error('download count');
 const links=await page.locator('a[href]').evaluateAll(a=>a.map(x=>x.href));for(const href of links){if(!fs.existsSync(new URL(href)))throw Error('missing link '+href);}
 await page.selectOption('#filter','all');await page.selectOption('#caseSelect','kitchen20_09');await page.screenshot({path:path.join(out,'report_desktop.png'),fullPage:true});
 await page.setViewportSize({width:390,height:844});await page.screenshot({path:path.join(out,'report_mobile.png'),fullPage:true});
 const noOverflow=await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth);if(!noOverflow)throw Error('mobile overflow');if(errors.length)throw Error(errors.join('\n'));
 fs.writeFileSync(path.join(out,'browser_validation.json'),JSON.stringify({passed:true,case_photo_switches:20,filters:[20,8,12],row_and_keyboard_selection:true,previous_next_wrap:true,map_toggles:4,download_cases:20,local_links:links.length,mobile_width:390,mobile_no_overflow:noOverflow,console_errors:errors,navigation_runs:0},null,2)+'\n');
 await browser.close();console.log('kitchen20 report checks passed');
})().catch(e=>{console.error(e);process.exit(1)});
