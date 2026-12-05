// Screenshots of every page, for design review: node shots.mjs OUTDIR [suffix]
import { chromium } from 'playwright';
const out = process.argv[2], suffix = process.argv[3] || '';
const url = process.env.EDITOR_URL || 'http://127.0.0.1:8765';
const browser = await chromium.launch({ channel: process.env.EDITOR_BROWSER || 'chrome', headless: true });
for (const [w, h, tag] of [[1440, 900, 'desk'], [390, 844, 'mobile']]) {
  const page = await browser.newPage({ viewport: { width: w, height: h }, deviceScaleFactor: 1 });
  await page.goto(url); await page.locator('.slide-choice').first().waitFor();
  await page.waitForTimeout(800);
  await page.screenshot({ path: `${out}/review-${tag}${suffix}.png` });
  if (tag === 'desk') {
    await page.screenshot({ path: `${out}/review-full${suffix}.png`, fullPage: true });
    for (const name of ['Evaluation', 'Activity']) {
      await page.getByRole('button', { name, exact: true }).click(); await page.waitForTimeout(900);
      await page.screenshot({ path: `${out}/${name.toLowerCase()}${suffix}.png` });
    }
  }
  await page.close();
}
await browser.close();
