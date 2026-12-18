const {chromium} = require('/tmp/navigation-report-browser/node_modules/playwright');
const fs = require('fs');

(async () => {
  const root = process.argv[2];
  const browser = await chromium.launch({
    executablePath: '/tmp/navigation-report-chrome/chrome-linux64/chrome',
    headless: true, args: ['--no-sandbox', '--disable-dev-shm-usage']
  });
  const page = await browser.newPage({viewport: {width: 1440, height: 1080}});
  const errors = [];
  page.on('pageerror', error => errors.push(String(error)));
  page.on('console', message => { if (message.type() === 'error') errors.push(message.text()); });
  await page.goto('file://' + root + '/Femto_Nav3D_Report.html', {waitUntil: 'load', timeout: 120000});
  await page.waitForFunction(() => window.nav3dQA, {timeout: 20000});
  const count = await page.locator('#case option').count();
  const videos = [];
  const videoCount = await page.locator('video').count();
  for (let index = 0; index < videoCount; index++) {
    const video = page.locator('video').nth(index);
    await video.scrollIntoViewIfNeeded();
    await video.evaluate(async element => { await element.play(); element.pause(); });
    await page.waitForFunction(index => document.querySelectorAll('video')[index].readyState >= 2, index);
    await video.evaluate(element => { element.currentTime = element.duration * .55; });
    await video.evaluate(async element => { await element.play(); });
    await page.waitForFunction(index => {
      const element = document.querySelectorAll('video')[index];
      return !element.seeking && element.readyState >= 2;
    }, index);
    await page.waitForTimeout(100);
    await video.evaluate(element => element.pause());
    videos.push(await video.evaluate(element => ({duration: element.duration, time: element.currentTime,
      readyState: element.readyState, error: element.error?.message ?? null})));
  }
  for (let index = 0; index < count; index++) await page.selectOption('#case', String(index));
  const cloud = page.locator('#cloud');
  await cloud.scrollIntoViewIfNeeded();
  const before = await cloud.evaluate(canvas => canvas.toDataURL());
  const bounds = await cloud.boundingBox();
  await page.mouse.move(bounds.x + bounds.width / 2, bounds.y + bounds.height / 2);
  await page.mouse.down();
  await page.mouse.move(bounds.x + bounds.width / 2 + 80, bounds.y + bounds.height / 2 - 30, {steps: 8});
  await page.mouse.up();
  const afterRotation = await cloud.evaluate(canvas => canvas.toDataURL());
  const rotated = before !== afterRotation;
  await page.locator('#height').fill('0.8');
  await page.locator('#height').dispatchEvent('input');
  const filtered = afterRotation !== await cloud.evaluate(canvas => canvas.toDataURL());
  await page.screenshot({path: root + '/browser_maps.png'});
  await page.evaluate(() => scrollTo(0, 0));
  await page.screenshot({path: root + '/browser_top.png'});
  await page.setViewportSize({width: 390, height: 844});
  const mobile = await page.evaluate(() => ({width: innerWidth,
    scrollWidth: document.documentElement.scrollWidth,
    overflow: document.documentElement.scrollWidth > innerWidth}));
  const expected = await page.evaluate(() => window.nav3dQA.caseCount);
  const result = {passed: count === expected && videoCount === count &&
    videos.every(video => video.readyState >= 2 && video.error === null) &&
    rotated && filtered && !mobile.overflow && !errors.length,
    case_count: count, videos, interactive_3d_rotation: rotated, height_filter: filtered, mobile, errors};
  fs.writeFileSync(root + '/browser_validation.json', JSON.stringify(result, null, 2));
  console.log(JSON.stringify(result));
  await browser.close();
  if (!result.passed) process.exit(1);
})().catch(error => { console.error(error); process.exit(1); });
