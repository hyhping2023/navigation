const {chromium}=require('/tmp/navigation-sim62-report-browser/node_modules/playwright');
const fs=require('fs'),path=require('path'),crypto=require('crypto'),{pathToFileURL}=require('url');
(async()=>{
 const browser=await chromium.launch({executablePath:'/home/data/huangyehua/.cache/ms-playwright/chromium-1140/chrome-linux/chrome',args:['--no-sandbox']});
 const file=path.join(__dirname,'index.html'), runs=[];
 try {
   for (const width of [390,1440]) {
     const ctx=await browser.newContext({offline:true,viewport:{width,height:900}});
     const page=await ctx.newPage();await page.goto(pathToFileURL(file).href);
     await page.waitForFunction(()=>document.querySelector('video').readyState>=1);
     const meta=await page.evaluate(()=>{
       const v=document.querySelector('video');
       return {width:v.videoWidth,height:v.videoHeight,duration:v.duration,embedded:v.src.startsWith('data:video/webm;base64,'),links:[...document.links].map(a=>a.getAttribute('href'))};
     });
     if(meta.width!==960||meta.height!==360||!meta.embedded||meta.links.some(x=>!fs.existsSync(path.resolve(__dirname,x)))) throw Error(JSON.stringify(meta));
     await page.locator('video').evaluate(async v=>{v.muted=true;v.currentTime=Math.max(0,v.duration-1);await v.play();});
     await page.waitForFunction(()=>document.querySelector('video').ended);
     runs.push({width,...meta,tail_playback:true});await ctx.close();
   }
 }finally {await browser.close();}
 fs.writeFileSync(path.join(__dirname,'browser.json'),JSON.stringify({passed:true,runs,html_sha256:crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex')},null,2));
})().catch(err=>{console.error(err);process.exit(1)});
