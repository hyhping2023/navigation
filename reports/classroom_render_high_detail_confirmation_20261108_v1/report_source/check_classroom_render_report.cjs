// Offline decoding and interaction checks for every configuration/view/mode/phase.
const {chromium} = require('/tmp/navigation-report-browser/node_modules/playwright');
const fs = require('fs');
const path = require('path');
const {pathToFileURL} = require('url');
(async () => {
  const out = path.resolve(process.argv[2]);
  const protocol = JSON.parse(fs.readFileSync(path.join(out, 'protocol.json')));
  const browser = await chromium.launch({executablePath:'/tmp/navigation-report-chrome/chrome-linux64/chrome',
    headless:true, args:['--no-sandbox','--disable-dev-shm-usage']});
  try {
    const page = await browser.newPage({viewport:{width:1440,height:1000}});
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    await page.goto(pathToFileURL(path.join(out, 'index.html')).href, {waitUntil:'load'});
    const waitImages = () => page.waitForFunction(() => [...document.images].every(i => i.complete && i.naturalWidth > 0));
    await waitImages();
    const links = await page.locator('a').evaluateAll(a => a.map(x => x.getAttribute('href')));
    for (const link of links) if (!fs.existsSync(path.resolve(out, link))) throw Error('Broken link: ' + link);
    let checks = 0;
    for (const profile of protocol.profiles) {
      await page.locator('#right').selectOption(profile.id);
      for (const phase of ['first', 'settled']) {
        await page.locator('#phase').selectOption(phase);
        for (const mode of ['rgb', 'depth']) {
          await page.locator('#mode').selectOption(mode);
          for (let view = 0; view < 4; view++) {
            await page.locator('#view').selectOption(String(view));
            await waitImages();
            const sizes = await page.locator('.pair img').evaluateAll(a => a.map(i => [i.naturalWidth, i.naturalHeight]));
            const expected = mode === 'rgb' ? [[1280,720],profile.rgb_resolution] : [[512,512],[512,512]];
            if (JSON.stringify(sizes) !== JSON.stringify(expected)) throw Error('Wrong image dimensions');
            checks++;
          }
        }
      }
    }
    await page.locator('#right').selectOption('rt2_full_1');
    await page.locator('#mode').selectOption('rgb');
    await page.locator('#view').selectOption('1');
    await page.locator('#phase').selectOption('first');
    await waitImages();
    await page.screenshot({path:path.join(out,'report_desktop.png')});
    await page.locator('.pair').screenshot({path:path.join(out,'lit_capture_comparison.png')});
    await page.setViewportSize({width:390,height:844});
    if (await page.evaluate(() => document.documentElement.scrollWidth > innerWidth + 1)) throw Error('Mobile horizontal overflow');
    await page.screenshot({path:path.join(out,'report_mobile.png')});
    if (errors.length) throw Error(errors.join('\n'));
    const receipt = {passed:true,configuration_view_mode_phase_pairs:checks,paired_images_checked:checks*2,
      links_checked:links.length,mobile_width:390,offline_images_embedded:true,errors};
    fs.writeFileSync(path.join(out,'browser_validation.json'),JSON.stringify(receipt,null,2)+'\n');
    console.log(JSON.stringify(receipt));
  } finally {
    await browser.close();
  }
})().catch(e => {console.error(e);process.exit(1)});
