const fs = require('fs');
const path = require('path');
const { chromium } = require('/tmp/navigation-report-browser/node_modules/playwright');
(async () => {
  const root = path.resolve(__dirname, '..');
  const browser = await chromium.launch({executablePath:'/tmp/navigation-report-chrome/chrome-linux64/chrome',headless:true,args:['--no-sandbox','--disable-dev-shm-usage']});
  const page = await browser.newPage({viewport:{width:1440,height:1100}});
  const errors = [], network = [], checks = [];
  page.on('pageerror', e => errors.push(e.message));
  page.on('request', r => {if (/^https?:/.test(r.url())) network.push(r.url())});
  const check = (name, passed) => {checks.push({name,passed});if(!passed) throw Error(name)};
  await page.goto('file://' + root + '/index.html');
  await page.locator('#view-image').evaluate(el => el.decode());
  check('initial_overview', await page.locator('body').getAttribute('data-view') === 'Overview');
  for (const view of ['Kitchen','Bathroom','Restroom','Corridor','Overview','Plan']) {
    await page.locator('button[data-view="'+view+'"]').click();
    await page.locator('#view-image').evaluate(el => el.decode());
    check('view_'+view, await page.locator('body').getAttribute('data-view') === view);
  }
  for(const view of ['Kitchen','Bathroom','Restroom']) {
    await page.locator('g.room[data-view="'+view+'"]').click();
    await page.selectOption('#camera-mode','robot');
    await page.locator('#view-image').evaluate(el => el.decode());
    check('height_view_'+view, await page.locator('body').getAttribute('data-view') === view+'Robot');
  }
  await page.locator('g.room[data-view="Corridor"]').focus();
  await page.keyboard.press('Enter');
  check('keyboard_room', await page.locator('body').getAttribute('data-view') === 'Corridor');
  check('corridor_mode_disabled', await page.locator('#camera-mode').isDisabled());
  await page.check('#show-routes');
  check('routes_shown', await page.locator('#routes').evaluate(el=>getComputedStyle(el).display!=='none'));
  await page.uncheck('#show-routes');
  check('routes_hidden', await page.locator('#routes').evaluate(el=>getComputedStyle(el).display==='none'));
  check('four_physics_checks', await page.locator('#checks tr').count() === 4);
  check('nine_images_decode', await page.evaluate(async()=>{
    const d=JSON.parse(document.getElementById('scene-data').textContent);
    const a=Object.values(d.images);await Promise.all(a.map(src=>{const im=new Image();im.src=src;return im.decode()}));return a.length===9;
  }));
  await page.locator('button[data-view="Overview"]').click();
  await page.locator('#view-image').evaluate(el => el.decode());
  const sizes=[];
  for(const width of [1440,768,390]) {
    await page.setViewportSize({width,height:1100});
    const dimensions=await page.evaluate(()=>({client:document.documentElement.clientWidth,scroll:document.documentElement.scrollWidth}));
    check('no_overflow_'+width, dimensions.scroll<=dimensions.client);
    sizes.push({width,...dimensions});
    if(width!==768) await page.screenshot({path:path.join(root,'outputs/scene_review_20261029_v3',width===390?'review_mobile.png':'review_desktop.png'),fullPage:true});
  }
  check('no_page_errors',errors.length===0);check('no_network',network.length===0);
  fs.writeFileSync(path.join(root,'logs/browser_validation.json'),JSON.stringify({recorded_at_utc:new Date().toISOString(),status:'passed',checks,sizes,errors,network},null,2)+'\n');
  await browser.close();console.log(JSON.stringify({checks:checks.length,status:'passed'}));
})().catch(e=>{console.error(e);process.exit(1)});
