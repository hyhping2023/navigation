const {chromium}=require('/tmp/navigation-report-browser/node_modules/playwright');
const fs=require('fs');

(async()=>{
  const root=process.argv[2];
  const browser=await chromium.launch({executablePath:'/tmp/navigation-report-chrome/chrome-linux64/chrome',headless:true,args:['--no-sandbox','--disable-dev-shm-usage']});
  const page=await browser.newPage({viewport:{width:1440,height:1080}}),errors=[];
  page.on('pageerror',e=>errors.push(String(e)));
  await page.goto('file://'+root+'/Femto_Stage2_Review.html',{waitUntil:'load',timeout:120000});
  await page.waitForFunction(()=>window.stage2QA);
  const count=await page.locator('#case option').count(),media=[];
  for(let i=0;i<count;i++){
    await page.selectOption('#case',String(i));
    await page.waitForFunction(i=>document.querySelector('#video'+i).readyState>=2,i,{timeout:30000});
    await page.evaluate(i=>{const v=document.querySelector('#video'+i);v.currentTime=v.duration*.6},i);
    await page.evaluate(i=>document.querySelector('#video'+i).play(),i);
    await page.waitForTimeout(100);
    media.push(await page.evaluate(i=>{const v=document.querySelector('#video'+i);v.pause();return{duration:v.duration,error:v.error?.message??null,readyState:v.readyState}},i));
  }
  await page.selectOption('#case',String(count-1));
  async function drag(selector){
    const canvas=page.locator(selector);await canvas.scrollIntoViewIfNeeded();
    const before=await canvas.evaluate(c=>c.toDataURL()),box=await canvas.boundingBox();
    await page.mouse.move(box.x+box.width/2,box.y+box.height/2);await page.mouse.down();
    await page.mouse.move(box.x+box.width/2+60,box.y+box.height/2-25,{steps:6});await page.mouse.up();
    return before!==(await canvas.evaluate(c=>c.toDataURL()));
  }
  const panned=await drag('#map'),rotated=await drag('#cloud');
  await page.locator('#height').fill('0.3');await page.locator('#height').dispatchEvent('input');
  await page.screenshot({path:root+'/browser_maps.png'});await page.evaluate(()=>scrollTo(0,0));
  await page.screenshot({path:root+'/browser_top.png'});
  await page.setViewportSize({width:390,height:844});
  const mobile=await page.evaluate(()=>({width:innerWidth,scrollWidth:document.documentElement.scrollWidth,overflow:document.documentElement.scrollWidth>innerWidth}));
  const record={passed:count===5&&media.every(m=>m.readyState>=2&&!m.error)&&panned&&rotated&&!mobile.overflow&&!errors.length,
    case_count:count,primary_attempts:4,additional_attempts:1,media,interactive_map_pan:panned,interactive_cloud_rotation:rotated,mobile,errors};
  fs.writeFileSync(root+'/browser_validation.json',JSON.stringify(record,null,2));console.log(JSON.stringify(record));
  await browser.close();if(!record.passed)process.exit(1);
})().catch(e=>{console.error(e);process.exit(1)});
