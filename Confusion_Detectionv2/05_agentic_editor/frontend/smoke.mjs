// Browser regression smoke test. Start serve.py before running npm run test:e2e.
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const url = process.env.EDITOR_URL || 'http://127.0.0.1:8000';
const browser = await chromium.launch({ channel: process.env.EDITOR_BROWSER || 'msedge', headless: true });
const page = await browser.newPage({ viewport: { width: 1440, height: 1080 }, deviceScaleFactor: 1 });
const errors = [];
page.on('pageerror', error => errors.push(error.message));
const screenshots = new URL('../../.cache/editor-ui/', import.meta.url);
await fs.mkdir(screenshots, { recursive: true });
try {
  await page.goto(`${url}/?demo=fast`);  // the replay's real pacing takes a minute or more
  const workspace = await page.evaluate(async () => (await fetch('/api/workspace')).json());

  // Live demo (default page): Run replays the pipeline, then shows the generated slide.
  await page.getByRole('heading', { name: 'From student questions to a new slide.' }).waitFor();
  await page.getByRole('button', { name: 'Run', exact: true }).click();
  await page.getByRole('button', { name: 'Run again', exact: true }).waitFor({ timeout: 40000 });
  await page.locator('.demo-result .slide-image.loaded').nth(1).waitFor({ timeout: 90000 });
  assert.equal(await page.locator('.demo-steps li.done').count(), await page.locator('.demo-steps li').count());
  await page.screenshot({ path: fileURLToPath(new URL('demo-desktop.png', screenshots)), animations: 'disabled' });

  // Teacher review: approve, then disapprove, a slide; undo both.
  await page.getByRole('tab', { name: 'Teacher review', exact: true }).click();
  await page.getByRole('heading', { name: 'Approve what helps students.' }).waitFor();
  await page.getByRole('tab', { name: /^All/ }).click();
  await page.locator('.teacher-card .slide-image.loaded').first().waitFor({ timeout: 90000 });
  const firstApprovable = page.locator('.teacher-card').filter({ hasText: 'Checks passed' }).first();
  const card = page.getByRole('article', { name: await firstApprovable.getAttribute('aria-label'), exact: true }).first();
  await card.getByRole('button', { name: 'Approve', exact: true }).click();
  await card.getByRole('button', { name: 'Approved', exact: true }).waitFor();
  await card.getByRole('button', { name: 'Approved', exact: true }).click();
  await card.getByRole('button', { name: 'Disapprove', exact: true }).click();
  await card.getByRole('button', { name: 'Disapproved', exact: true }).waitFor();
  await card.getByRole('button', { name: 'Disapproved', exact: true }).click();
  await card.getByRole('button', { name: 'Approve', exact: true }).waitFor();
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth));
  await page.screenshot({ path: fileURLToPath(new URL('teacher-desktop.png', screenshots)), animations: 'disabled' });

  // Presentation: gap, its questions, the added slide, the gap report; next gap.
  await page.getByRole('tab', { name: 'Presentation', exact: true }).click();
  await page.getByRole('tab', { name: /^All that passed checks/ }).click();
  await page.locator('.present-slide .slide-image.loaded').waitFor({ timeout: 90000 });
  for (const label of ['01 · THE GAP', '04 · THE GAP REPORT']) assert.ok((await page.locator('.present-stage').innerText()).includes(label));
  assert.ok(await page.locator('.present-questions li').count() > 0);
  await page.getByRole('button', { name: 'Next gap', exact: true }).click();
  await page.getByText(/^2 \/ \d+$/).waitFor();
  await page.screenshot({ path: fileURLToPath(new URL('presentation-desktop.png', screenshots)), animations: 'disabled' });

  // Topics workspace: original vs proposed slide, approval bar, evidence tabs.
  await page.getByRole('button', { name: 'Topics workspace', exact: true }).click();
  await page.getByRole('heading', { name: 'Make room for understanding.' }).waitFor();
  await page.locator('.comparison-grid .slide-image.loaded').first().waitFor({ timeout: 90000 });
  await page.locator('.comparison-grid .slide-image.loaded').nth(1).waitFor({ timeout: 90000 });
  assert.equal(await page.locator('[role="alert"]').count(), 0);
  await page.locator('.comparison-grid .slide-image').first().hover();
  await page.getByRole('button', { name: /^Enlarge Original slide/ }).click();
  await page.getByRole('dialog').waitFor();
  await page.keyboard.press('Escape');
  await page.getByRole('dialog').waitFor({ state: 'hidden' });
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth));
  await page.screenshot({ path: fileURLToPath(new URL('review-desktop.png', screenshots)), animations: 'disabled' });
  const approve = page.getByRole('button', { name: 'Approve change', exact: true });
  const clear = page.getByRole('button', { name: 'Clear decision', exact: true });
  if (await clear.count()) { await clear.click(); await approve.waitFor(); }  // a decision left by an earlier run
  if (await approve.isEnabled()) {
    assert.ok((await page.locator('.approval-bar').innerText()).includes('Pending your approval'));
    await approve.click();
    await page.getByRole('button', { name: 'Approved', exact: true }).waitFor();
    await page.getByRole('button', { name: 'Clear decision', exact: true }).click();
    await approve.waitFor();
    await page.reload();  // the app reopens on Live demo
    await page.getByRole('button', { name: 'Topics workspace', exact: true }).click();
    await page.getByText('Pending your approval', { exact: true }).waitFor();
  }
  const blockedChoice = page.locator('.proposal-switcher button').filter({ has: page.locator('.mini-dot.blocked') }).first();
  if (await blockedChoice.count()) {
    await blockedChoice.click();
    await page.getByText('Why approval is blocked', { exact: true }).waitFor();
    assert.equal(await approve.isEnabled(), false);
    assert.ok((await page.locator('.findings li').first().innerText()).length > 20);
    await page.locator('.proposal-switcher button').filter({ has: page.locator('.mini-dot.pass') }).first().click();
  }
  for (const name of ['Gap report', 'Slide text', 'Suggested text', 'Student questions']) {
    await page.getByRole('tab', { name, exact: name !== 'Student questions' }).click();
  }
  await page.getByRole('button', { name: 'Evaluation', exact: true }).click();
  await page.getByRole('heading', { name: 'Evidence, before confidence.' }).waitFor();
  const beforeAfter = await page.evaluate(async () => (await fetch('/api/evaluation/before-after')).json());
  if (beforeAfter.available) {
    await page.getByRole('heading', { name: 'Did the new slides close the gaps?' }).waitFor();
    for (const title of ['Questions answered', 'Content changes', 'By topic']) await page.getByRole('heading', { name: title, exact: true }).waitFor();
    await page.getByRole('row').filter({ hasText: 'In gaps before' }).getByText('Reduced', { exact: true }).waitFor();
    assert.ok(await page.locator('.ba-table [role="row"]').count() > 1);
    for (const gone of ['Retrieval evidence', 'Gap types']) assert.equal(await page.getByRole('heading', { name: gone, exact: true }).count(), 0);
  }
  const downloadWait = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Review form', exact: true }).click();
  const download = await downloadWait;
  const stream = await download.createReadStream();
  const chunks = []; for await (const chunk of stream) chunks.push(chunk);
  const form = JSON.parse(Buffer.concat(chunks).toString());
  assert.equal(form.questions.length, workspace.question_count);
  await page.locator('input[type=file]').setInputFiles({ name: 'blank-review.json', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify(form)) });
  await page.getByRole('heading', { name: 'Review completeness & outcomes' }).waitFor();
  assert.ok((await page.locator('.stats-grid').first().innerText()).includes('Not measured'));
  await page.screenshot({ path: fileURLToPath(new URL('evaluation-desktop.png', screenshots)), fullPage: true });
  await page.getByRole('button', { name: 'Activity', exact: true }).click();
  await page.getByRole('heading', { name: 'Nothing behind the curtain.' }).waitFor();
  await page.locator('summary').click();
  assert.ok((await page.locator('.policy-grid').innerText()).includes('Groq'));
  await page.getByRole('button', { name: 'Evaluation', exact: true }).click();
  await page.getByRole('heading', { name: 'Review completeness & outcomes' }).waitFor();
  assert.equal(await page.getByRole('button', { name: 'Layout repairs', exact: true }).count(), 0);  // removed from the rail
  await page.getByRole('button', { name: 'Topics workspace', exact: true }).click();
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByRole('heading', { name: 'Make room for understanding.' }).waitFor();
  await page.locator('.comparison-grid .slide-image.loaded').nth(1).waitFor({ timeout: 90000 });
  await page.locator('[role="status"]').waitFor({ state: 'hidden', timeout: 8000 });
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), 'Mobile page must not overflow horizontally');
  await page.screenshot({ path: fileURLToPath(new URL('review-mobile.png', screenshots)), fullPage: true, animations: 'disabled' });
  assert.deepEqual(errors, []);
  console.log(`Browser smoke passed (${workspace.subtitle || workspace.title}): live demo run, teacher review approve/disapprove/reset, presentation, real previews, approval/reset, tabs, review download/upload, activity, desktop/mobile layouts, no page errors.`);
} finally { await browser.close(); }
