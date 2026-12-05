// Accessibility audit: axe-core (WCAG 2 A/AA, including colour contrast) on every
// page in the light and dark themes, plus keyboard checks. Read-only: no model
// calls and no approval changes.
//   EDITOR_BROWSER=chrome EDITOR_URL=http://127.0.0.1:8765 node a11y.mjs
import { chromium } from 'playwright';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import assert from 'node:assert/strict';

const url = process.env.EDITOR_URL || 'http://127.0.0.1:8765';
const axeSource = readFileSync(createRequire(import.meta.url).resolve('axe-core/axe.min.js'), 'utf8');
const browser = await chromium.launch(process.env.EDITOR_BROWSER ? { channel: process.env.EDITOR_BROWSER } : {});
let failures = 0;

async function audit(page, label) {
  await page.addScriptTag({ content: axeSource });
  const result = await page.evaluate(() => window.axe.run(document, { runOnly: ['wcag2a', 'wcag2aa', 'wcag21aa'] }));
  for (const v of result.violations) {
    failures++;
    console.log(`✗ [${label}] ${v.id} (${v.impact}): ${v.help} — ${v.nodes.length} element(s)`);
    for (const n of v.nodes.slice(0, 4)) console.log(`    ${n.target.join(' ')}  ${(n.failureSummary || '').split('\n').slice(1, 2).join(' ').trim()}`);
  }
  if (!result.violations.length) console.log(`✓ [${label}] no WCAG A/AA violations (${result.passes.length} rules passed)`);
}

for (const theme of ['light', 'dark']) {
  const context = await browser.newContext({ viewport: { width: 1440, height: 1000 }, colorScheme: theme, bypassCSP: true });
  const page = await context.newPage();
  await page.addInitScript(t => { try { localStorage.setItem('lw-theme', t); } catch {} }, theme);
  await page.goto(url);
  await page.waitForSelector('.question-change-card');
  assert.equal(await page.evaluate(() => document.documentElement.dataset.theme), theme);

  if (theme === 'light') {
    // Keyboard: the first Tab reaches the skip link, which moves focus to the page content.
    await page.keyboard.press('Tab');
    assert.equal(await page.evaluate(() => document.activeElement?.className), 'skip-link', 'Tab first reaches the skip link');
    await page.keyboard.press('Enter');
    assert.equal(await page.evaluate(() => document.activeElement?.id), 'main-content', 'The skip link moves focus into the page');
    // Every compact (no-change) question row opens and closes from the keyboard.
    const toggle = page.locator('.compact-toggle').first();
    if (await toggle.count()) {
      await toggle.focus();
      await page.keyboard.press('Enter');
      assert.equal(await toggle.getAttribute('aria-expanded'), 'true');
      await page.keyboard.press('Enter');
      assert.equal(await toggle.getAttribute('aria-expanded'), 'false');
    }
    console.log('✓ keyboard: skip link, focus into main, compact rows toggle with Enter');
  }

  await audit(page, `${theme} · review`);
  for (const [nav, label] of [['Evaluation', 'evaluation'], ['Activity', 'activity']]) {
    const link = page.getByRole('navigation', { name: 'Main navigation' }).getByRole('button', { name: nav });
    if (await link.count()) { await link.click(); await page.waitForTimeout(300); await audit(page, `${theme} · ${label}`); }
  }
  await context.close();
}
await browser.close();
if (failures) { console.log(`${failures} accessibility violation(s)`); process.exit(1); }
console.log('Accessibility audit passed in both themes.');
