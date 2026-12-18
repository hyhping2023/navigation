const {chromium}=require('/tmp/navigation-report-browser/node_modules/playwright');
const fs=require('fs'),path=require('path');
(async()=>{
 const b=await chromium.launch({executablePath:'/tmp/navigation-report-chrome/chrome-linux64/chrome',headless:true,args:['--no-sandbox','--disable-gpu','--disable-dev-shm-usage']});
 const p=await b.newPage({viewport:{width:1440,height:1000}}),errors=[];
 p.on('pageerror',e=>errors.push(String(e)));
 try{
  await p.goto('file://'+path.join(__dirname,'index.html'));
  const text=await p.locator('body').innerText();
  for(const s of ['rgbd-v2final','实时仍未通过','同一已知起点 3/3','并非完整6DoF','1556/1557'])if(!text.includes(s))throw Error('Missing scope '+s);
  const links=await p.locator('a').evaluateAll(xs=>xs.map(e=>e.getAttribute('href')));
  for(const link of links)if(!fs.existsSync(path.resolve(__dirname,link)))throw Error('Broken link '+link);
  if(await p.locator('video').count()!==3)throw Error('Need all3final videos');
  const videos=[];
  for(let i=0;i<3;i++){
   const v=p.locator('video').nth(i);
   await v.evaluate(async e=>{e.muted=true;await e.play();e.pause();e.currentTime=e.duration*.5;});
   await p.waitForTimeout(300);
   const data=await v.evaluate(e=>({duration:e.duration,width:e.videoWidth,height:e.videoHeight,currentTime:e.currentTime,error:e.error?.message}));
   if(!(data.duration>60&&data.width>0&&!data.error))throw Error('Video failure '+JSON.stringify(data));
   videos.push(data);
  }
  for(const img of await p.locator('img').all()){
   await img.scrollIntoViewIfNeeded();await img.evaluate(e=>e.decode());
  }
  await p.evaluate(()=>scrollTo(0,0));await p.screenshot({path:path.join(__dirname,'summary_desktop.png')});
  await p.setViewportSize({width:390,height:844});await p.evaluate(()=>scrollTo(0,0));
  if(await p.evaluate(()=>document.documentElement.scrollWidth>innerWidth+1))throw Error('Mobile overflow');
  await p.screenshot({path:path.join(__dirname,'summary_mobile.png')});
  if(errors.length)throw Error(errors.join('\n'));
  fs.writeFileSync(path.join(__dirname,'browser_validation.json'),JSON.stringify({passed:true,videos,links,errors,mobile_width:390,new_native_navigation:0},null,2));
  console.log(JSON.stringify({passed:true,videos}));
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
