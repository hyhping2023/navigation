const fs = require('fs');
const path = require('path');
const {chromium} = require('/tmp/navigation-report-browser/node_modules/playwright');

(async () => {
  const browser = await chromium.launch({executablePath: '/tmp/navigation-report-chrome/chrome-linux64/chrome',
    headless: true, args: ['--no-sandbox', '--disable-dev-shm-usage']});
  let failed = false;
  for (const folder of process.argv.slice(2)) {
    const page = await browser.newPage({viewport: {width: 1440, height: 1080}});
    const errors = [];
    page.on('pageerror', error => errors.push(String(error)));
    await page.goto('file://' + path.resolve(folder, 'Partial_Failure_Report.html'), {waitUntil: 'load', timeout: 120000});
    const video = page.locator('video');
    await video.evaluate(async element => {await element.play(); element.pause();});
    await page.waitForFunction(() => document.querySelector('video').readyState >= 2);
    await video.evaluate(element => {element.currentTime = element.duration * .55;});
    await video.evaluate(async element => {await element.play();});
    await page.waitForFunction(() => {const v = document.querySelector('video'); return !v.seeking && v.readyState >= 2;});
    await video.evaluate(element => element.pause());
    const state = await video.evaluate(element => ({duration: element.duration, readyState: element.readyState,
      error: element.error?.message ?? null}));
    await page.setViewportSize({width: 390, height: 844});
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth > innerWidth);
    const receipt = JSON.parse(fs.readFileSync(path.join(folder, 'partial_media_receipt.json'), 'utf8'));
    const result = {passed: receipt.all_recorded_frames_included && receipt.inputs_unchanged &&
      !receipt.GT_trajectory_fabricated && Math.abs(state.duration - receipt.frames / 10) < .11 &&
      !state.error && !overflow && !errors.length, scope: 'partial_media_only_not_navigation_or_safety_acceptance',
      state, overflow, errors};
    fs.writeFileSync(path.join(folder, 'browser_validation_partial.json'), JSON.stringify(result, null, 2));
    console.log(JSON.stringify({folder, ...result}));
    failed ||= !result.passed;
    await page.close();
  }
  await browser.close();
  if (failed) process.exit(1);
})().catch(error => {console.error(error); process.exit(1);});
