// Validate the local self-contained report, both camera modes and all four views.
const {chromium}=require('/tmp/navigation-report-browser/node_modules/playwright');
const fs=require('fs');const path=require('path');const {pathToFileURL}=require('url');
(async()=>{
  const out=path.resolve(process.argv[2]);
  const browser=await chromium.launch({executablePath:'/tmp/navigation-report-chrome/chrome-linux64/chrome',
    headless:true,args:['--no-sandbox','--disable-dev-shm-usage']});
  const page=await browser.newPage({viewport:{width:1440,height:1000}});
  const errors=[];page.on('pageerror',e=>errors.push(e.message));
  await page.goto(pathToFileURL(path.join(out,'index.html')).href,{waitUntil:'load'});
  await page.waitForFunction(()=>[...document.images].every(i=>i.complete&&i.naturalWidth>0));
  const links=await page.locator('a').evaluateAll(a=>a.map(x=>x.getAttribute('href')));
  for(const link of links)if(!fs.existsSync(path.resolve(out,link)))throw Error('Broken report link: '+link);
  let modes=0;
  for(const mode of ['rgb','depth']){
    await page.locator('#mode').selectOption(mode);
    for(let view=0;view<4;view++){
      await page.locator('#view').selectOption(String(view));
      await page.waitForFunction(()=>[...document.images].every(i=>i.complete&&i.naturalWidth>0));
      const sizes=await page.locator('.pair img').evaluateAll(a=>a.map(i=>[i.naturalWidth,i.naturalHeight]));
      const expected=mode==='rgb'?[1280,720]:[512,512];
      if(sizes.some(s=>s[0]!==expected[0]||s[1]!==expected[1]))throw Error('Wrong decoded camera dimensions');
      modes++;
    }
  }
  await page.locator('#mode').selectOption('rgb');await page.locator('#view').selectOption('1');
  await page.waitForFunction(()=>[...document.images].every(i=>i.complete&&i.naturalWidth>0));
  await page.screenshot({path:path.join(out,'report_desktop.png')});
  await page.locator('.pair').screenshot({path:path.join(out,'lit_scene_comparison.png')});
  await page.setViewportSize({width:390,height:844});
  const overflow=await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth+1);
  if(overflow)throw Error('Report has mobile horizontal overflow');
  await page.screenshot({path:path.join(out,'report_mobile.png')});
  if(errors.length)throw Error(errors.join('\n'));
  const receipt={passed:true,interactive_view_mode_pairs:modes,paired_images_checked:modes*2,
    offline_images_embedded:true,links_checked:links.length,mobile_width:390,errors};
  fs.writeFileSync(path.join(out,'browser_validation.json'),JSON.stringify(receipt,null,2)+'\n');
  await browser.close();console.log(JSON.stringify(receipt));
})().catch(e=>{console.error(e);process.exit(1)});
