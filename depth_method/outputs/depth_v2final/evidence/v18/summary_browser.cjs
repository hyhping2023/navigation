const {chromium}=require('/tmp/navigation-report-browser/node_modules/playwright');
const fs=require('fs'),path=require('path');
(async()=>{
 const browser=await chromium.launch({executablePath:'/tmp/navigation-report-chrome/chrome-linux64/chrome',headless:true,args:['--no-sandbox','--disable-gpu','--disable-dev-shm-usage']});
 const page=await browser.newPage({viewport:{width:1440,height:1100}}),errors=[];
 page.on('pageerror',e=>errors.push(String(e)));
 try{
  await page.goto('file://'+path.join(__dirname,'Stability_Summary.html'));
  const text=await page.locator('body').innerText();
  for(const phrase of ['停止针对这个基准继续调参','不是三个不同case','实时未通过'])if(!text.includes(phrase))throw Error('Missing scope: '+phrase);
  if(await page.locator('tbody tr').count()!==3)throw Error('Expected all three predeclared trials');
  const links=await page.locator('a').evaluateAll(xs=>xs.map(x=>x.getAttribute('href')));
  if(links.length!==6||links.some(x=>!fs.existsSync(path.resolve(__dirname,x))))throw Error('Broken report links');
  await page.screenshot({path:path.join(__dirname,'summary_desktop.png'),fullPage:true});
  await page.setViewportSize({width:390,height:844});
  if(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth+1))throw Error('Mobile overflow');
  await page.screenshot({path:path.join(__dirname,'summary_mobile.png'),fullPage:true});
  if(errors.length)throw Error(errors.join('\n'));
  fs.writeFileSync(path.join(__dirname,'summary_browser_validation.json'),JSON.stringify({passed:true,trials:3,distinct_cases:1,mobile_width:390,links,errors},null,2));
  console.log(JSON.stringify({passed:true,trials:3}));
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
