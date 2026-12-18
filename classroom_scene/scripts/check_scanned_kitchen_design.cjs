const {chromium} = require('/tmp/navigation-report-browser/node_modules/playwright');
const fs = require('fs'), path = require('path'), {pathToFileURL} = require('url');
(async () => {
  const out = path.resolve(process.argv[2]);
  const layout = JSON.parse(fs.readFileSync(path.join(out, 'layout.json')));
  const capture = JSON.parse(fs.readFileSync(path.join(out, 'capture_result.json')));
  const browser = await chromium.launch({executablePath:'/tmp/navigation-report-chrome/chrome-linux64/chrome',
    headless:true,args:['--no-sandbox','--disable-dev-shm-usage']});
  try {
    const page = await browser.newPage({viewport:{width:1440,height:1100}});
    const errors = [];
    page.on('pageerror',e => errors.push(e.message));
    await page.goto(pathToFileURL(path.join(out,'index.html')).href);
    let imageChecks = 0;
    for (const mode of ['rgb','depth']) {
      await page.locator('#mode').selectOption(mode);
      for (const view of capture.views) {
        await page.locator('#view').selectOption(view.id);
        await page.waitForFunction(() => document.querySelector('#render').complete && document.querySelector('#render').naturalWidth > 0);
        const size = await page.locator('#render').evaluate(i => [i.naturalWidth,i.naturalHeight]);
        const expected = mode === 'rgb' ? [1280,720] : [512,512];
        if (JSON.stringify(size) !== JSON.stringify(expected)) throw Error('Unexpected image resolution');
        imageChecks++;
      }
    }
    for (const object of layout.objects) {
      // Supported items cover the support's center in a top view; select the
      // whole support through its visible table row, not through the fridge.
      await page.locator('tr[data-object="'+object.id+'"]').click();
      if (await page.locator('#object_title').textContent() !== object.label) throw Error('Wrong object details');
      const group = page.locator('#plan [data-object="'+object.id+'"]');
      await group.focus();
      await group.press('Enter');
      if (await page.locator('#object_title').textContent() !== object.label) throw Error('SVG keyboard selection failed');
      const label = group.locator('text');
      if (await label.count()) {
        await label.click();
        if (await page.locator('#object_title').textContent() !== object.label) throw Error('SVG label click failed');
      }
    }
    for (const [input,group] of [['show_reservations','reservations'],['show_approaches','approaches']]) {
      await page.locator('#'+input).uncheck();
      if (await page.locator('#'+group).evaluate(e => getComputedStyle(e).display) !== 'none') throw Error('Overlay toggle failed');
      await page.locator('#'+input).check();
      if (await page.locator('#'+group).evaluate(e => getComputedStyle(e).display) === 'none') throw Error('Overlay toggle failed');
    }
    const links = await page.locator('a').evaluateAll(a => a.map(x => x.getAttribute('href')));
    for (const link of links) if (!fs.existsSync(path.resolve(out,link))) throw Error('Broken link '+link);
    await page.locator('#mode').selectOption('rgb');
    await page.locator('#view').selectOption('corner');
    await page.waitForFunction(() => document.querySelector('#render').complete && document.querySelector('#render').naturalWidth === 1280);
    await page.screenshot({path:path.join(out,'report_desktop.png')});
    await page.locator('#plan').screenshot({path:path.join(out,'floorplan.png')});
    await page.setViewportSize({width:390,height:844});
    if (await page.evaluate(() => document.documentElement.scrollWidth > innerWidth + 1)) throw Error('Mobile overflow');
    await page.screenshot({path:path.join(out,'report_mobile.png')});
    if (errors.length) throw Error(errors.join('\n'));
    const receipt = {passed:true,view_mode_checks:imageChecks,object_clicks:layout.objects.length,
      overlay_toggle_checks:4,links_checked:links.length,mobile_width:390,errors};
    fs.writeFileSync(path.join(out,'browser_validation.json'),JSON.stringify(receipt,null,2)+'\n');
    console.log(JSON.stringify(receipt));
  } finally {
    await browser.close();
  }
})().catch(e => {console.error(e);process.exit(1)});
