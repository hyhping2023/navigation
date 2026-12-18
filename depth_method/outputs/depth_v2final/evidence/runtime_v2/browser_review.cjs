const {chromium}=require('/tmp/navigation-report-browser/node_modules/playwright');
const fs=require('fs'),path=require('path');
(async()=>{
 const browser=await chromium.launch({executablePath:'/tmp/navigation-report-chrome/chrome-linux64/chrome',headless:true,args:['--no-sandbox','--disable-gpu','--disable-dev-shm-usage']});
 const page=await browser.newPage({viewport:{width:1440,height:1100}}),errors=[];
 page.on('pageerror',e=>errors.push(String(e)));
 try{
  await page.goto('file://'+path.join(__dirname,'Runtime_Execution_Report.html'));
  const text=await page.locator('body').innerText();
  for(const phrase of ['实时未通过','新原生导航 0','2581帧','8次零指令','场景ID均为0','增量瓦片重建尚未实现'])if(!text.includes(phrase))throw Error('Missing scope '+phrase);
  const links=await page.locator('a').evaluateAll(xs=>xs.map(x=>x.getAttribute('href')));
  const broken=links.filter(x=>!fs.existsSync(path.resolve(__dirname,x)));
  if(broken.length)throw Error('Broken report link '+broken.join(','));
  if(await page.locator('#rebuild option').count()!==10)throw Error('Need all10rebuild events');
  await page.locator('#rebuild').selectOption('9');
  if(!(await page.locator('#rebuildInfo').innerText()).includes('地图结果一致'))throw Error('Rebuild selection failed');
  for(const key of ['0','1','2']){
   await page.locator('#trace').selectOption(key);
   if(!(await page.locator('#traceInfo').innerText()).includes('实际相邻写入间隔'))throw Error('Stress selection failed');
  }
  await page.locator('#chart').hover();
  if(!(await page.locator('#traceInfo').innerText()).includes('原门限150毫秒'))throw Error('Hover metric failed');
  await page.evaluate(()=>window.scrollTo(0,0));
  await page.screenshot({path:path.join(__dirname,'report_top.png')});
  await page.screenshot({path:path.join(__dirname,'report_desktop.png'),fullPage:true});
  await page.locator('#chart').screenshot({path:path.join(__dirname,'control_trace_review.png')});
  await page.setViewportSize({width:390,height:844});
  await page.evaluate(()=>window.scrollTo(0,0));
  if(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth+1))throw Error('Mobile overflow');
  await page.screenshot({path:path.join(__dirname,'report_mobile_top.png')});
  await page.screenshot({path:path.join(__dirname,'report_mobile.png'),fullPage:true});
  if(errors.length)throw Error(errors.join('\n'));
  fs.writeFileSync(path.join(__dirname,'browser_validation.json'),JSON.stringify({passed:true,replay_frames:2581,saved_maps:520,stress_traces:3,rebuild_events:10,zero_native_attempts:8,new_navigation:0,real_time_accepted:false,mobile_width:390,links,errors},null,2));
  console.log(JSON.stringify({passed:true}));
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
