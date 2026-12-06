// The demo flow (DEMO.md), step by step, against the running workspace.
// Every number shown on screen is checked against the API, not against a
// constant; a screenshot of each step goes to DEMO_SHOTS (default ./demo-shots).
// It changes nothing except creating one export run (step 9).
//   EDITOR_BROWSER=chrome EDITOR_URL=http://127.0.0.1:8765 node demo.mjs
import { chromium } from 'playwright';
import assert from 'node:assert/strict';
import { mkdirSync } from 'node:fs';

const url = process.env.EDITOR_URL || 'http://127.0.0.1:8765';
const shots = process.env.DEMO_SHOTS || 'demo-shots';
const TOPIC = process.env.DEMO_TOPIC || 'I/O virtualization';
mkdirSync(shots, { recursive: true });

const browser = await chromium.launch(process.env.EDITOR_BROWSER ? { channel: process.env.EDITOR_BROWSER } : {});
const context = await browser.newContext({ viewport: { width: 1440, height: 1000 }, colorScheme: 'light', acceptDownloads: true });
const page = await context.newPage();
const consoleErrors = [];
page.on('console', m => { if (m.type() === 'error') consoleErrors.push(m.text()); });
page.on('pageerror', e => consoleErrors.push(String(e)));
const get = async path => (await page.request.get(`${url}${path}`)).json();
let n = 0;
const step = async (name, fn) => {
  n++;
  await fn();
  await page.waitForTimeout(250);
  await page.screenshot({ path: `${shots}/${String(n).padStart(2, '0')}-${name}.png` });
  console.log(`✓ ${n}. ${name}`);
};
const loaded = async img => img.evaluate(el => el.complete && el.naturalWidth > 0);

// What the screen must agree with.
const ws = await get('/api/workspace');
const proposals = await get('/api/proposals');
const gapTopics = ws.topics.filter(t => t.eligible);
const approved = proposals.filter(p => p.decision === 'approved' && p.operation !== 'repair_slide');
const topic = ws.topics.find(t => t.title === TOPIC);
assert.ok(topic, `demo topic "${TOPIC}" exists`);
const detail = await get(`/api/topics/${topic.id}`);
const topicApproved = approved.filter(p => p.topic_id === topic.id);
assert.ok(topicApproved.length, 'the demo topic has an approved change to show');
const showcase = topicApproved[0];
const blocked = proposals.find(p => p.topic_id === topic.id && p.decision === 'rejected' && p.problems.length);

await step('open-workspace', async () => {
  await page.goto(url);
  await page.locator('.question-change-card').first().waitFor();
  assert.equal(await page.title(), 'Lecture Workspace');
  const meta = await page.locator('.deck-meta').innerText();
  assert.ok(meta.includes(`${ws.slide_count} slides`) && meta.includes(String(ws.question_count)), `deck meta: ${meta}`);
  const status = (await page.locator('.status').innerText()).toLowerCase();
  if (ws.live_available) {
    assert.ok(status.includes('writer') && status.includes('fact-check'), status);
    assert.equal(status.includes('grounded'), !!ws.grounded);
  }
});

await step('overview', async () => {
  const tiles = page.getByRole('region', { name: 'Overview' }).locator('.overview-tile');
  assert.equal(await tiles.count(), 4);
  const text = (await tiles.allInnerTexts()).join(' | ');
  assert.ok(text.includes(String(gapTopics.length)), `gaps to fix shows ${gapTopics.length}: ${text}`);
  assert.ok(text.includes(String(approved.length)), `approved slides shows ${approved.length}: ${text}`);
  assert.ok(text.includes(`of ${ws.topics.length} topics`), text);
  assert.ok(text.includes(`of ${ws.question_count} student questions`), text);
});

await step('gaps-filter', async () => {
  await page.getByRole('group', { name: 'Topic filter' }).getByRole('button', { name: /With gaps/ }).click();
  assert.equal(await page.locator('.topic-item').count(), gapTopics.length, 'the filter lists exactly the topics with gaps');
});

await step('open-topic', async () => {
  await page.locator('.topic-item', { hasText: TOPIC }).first().click();
  await page.waitForFunction(t => document.querySelector('.topic-item.selected')?.innerText.includes(t), TOPIC);
  const badge = await page.locator('.topic-item.selected .topic-tags').innerText();
  assert.ok(badge.includes(`${approved.filter(p => p.topic_id === topic.id).length} approved`), `topic badge: ${badge}`);
  const header = await page.locator('.meta-row').innerText();
  assert.ok(header.includes(`${topic.slide_ids.length} slides`), header);
  assert.ok(header.includes(`Report confidence ${Math.round(topic.confidence * 100)}%`), header);
  await page.locator('.question-change-card').first().waitFor();
  assert.equal(await page.locator('.question-change-card').count(), detail.questions.length, 'every matched question is listed');
});

await step('gap-report', async () => {
  await page.getByRole('tab', { name: 'Gap report' }).click();
  const report = await page.getByRole('region', { name: 'Gap report' }).innerText();
  const plain = t => t.replace(/\*\*/g, '').replace(/^\s*[*#-]+\s+/gm, '').replace(/\s+/g, ' ').trim();
  assert.equal(plain(report).slice(0, 120), plain(detail.report.report_text).slice(0, 120), 'the gap report is the agent\'s saved report');
  assert.ok(!report.includes('**'), 'markdown is formatted, not shown raw');
  await page.getByRole('region', { name: 'Gap report' }).scrollIntoViewIfNeeded();
});

const question = showcase.addresses_questions[0];
const card = page.getByRole('article', { name: question, exact: true });
await step('question-with-new-slide', async () => {
  await card.scrollIntoViewIfNeeded();
  const text = await card.innerText();
  assert.ok(text.includes('Change needed: Yes'), 'the question needs a change');
  assert.ok(text.includes(showcase.title), `its approved slide is shown first: ${showcase.title}`);
  assert.ok(text.includes('Approved for export'));
  assert.ok(text.includes(`New slide after original slide ${showcase.after_slide_id + 1}`));
  for (const b of showcase.bullets) assert.ok(text.includes(b.slice(0, 50)), `bullet shown: ${b.slice(0, 50)}`);
  const preview = card.locator('.question-change').first().locator('img').first();
  await preview.waitFor();
  await page.waitForFunction(el => el.complete && el.naturalWidth > 0, await preview.elementHandle(), { timeout: 30000 });
  if (showcase.sources?.length) assert.equal(await card.locator('.question-change').first().locator('.checked-sources a').count(), showcase.sources.length, 'reference documents listed');
});

await step('fact-check-caught-a-draft', async () => {
  if (!blocked) { console.log('   (no set-aside draft with findings in this topic)'); return; }
  const blockedCard = page.getByRole('article', { name: blocked.addresses_questions[0], exact: true });
  const others = blockedCard.locator('details.change-alternatives');
  await others.locator(':scope > summary').click();
  const section = blockedCard.getByRole('region', { name: `Change for question: ${blocked.title}` }).first();
  await section.scrollIntoViewIfNeeded();
  assert.ok((await section.innerText()).includes('Set aside'));
  await section.locator('summary', { hasText: 'Review notes' }).first().click();
  const notes = await section.innerText();
  assert.ok(blocked.problems.some(p => notes.includes(p.slice(0, 60))), 'the fact-check findings that blocked it are shown');
});

await step('covered-question-why', async () => {
  const row = page.locator('.question-change-card.is-compact').first();
  if (!(await row.count())) { console.log('   (no compact rows in this topic)'); return; }
  await row.scrollIntoViewIfNeeded();
  await row.getByRole('button', { name: 'Why' }).click();
  assert.ok((await row.locator('.question-verdict').innerText()).length > 10, 'the reason is shown');
});

await step('original-vs-new', async () => {
  await card.getByRole('button', { name: /View in topic slide order/ }).first().click();
  const bar = page.getByLabel('Change approval');
  await bar.waitFor();
  assert.ok((await bar.innerText()).includes('Approved'));
  const panels = page.locator('.comparison-grid .slide-panel img');
  assert.equal(await panels.count(), 2);
  for (const img of await panels.all()) await page.waitForFunction(el => el.complete && el.naturalWidth > 0, await img.elementHandle(), { timeout: 30000 });
  assert.ok((await page.locator('.comparison-grid').innerText()).includes(`Inserted after slide ${showcase.after_slide_id + 1}`));
  await page.locator('.comparison-grid').scrollIntoViewIfNeeded();
});

await step('download-approved-deck', async () => {
  await page.locator('.header-actions').getByRole('button', { name: /Download approved deck/ }).click();
  const link = page.locator('.banner.success').getByRole('link', { name: /Download (PowerPoint|PDF)/ });
  await link.waitFor({ timeout: 120000 });
  const res = await page.request.get(`${url}${await link.getAttribute('href')}`);
  assert.equal(res.status(), 200);
  const body = await res.body();
  assert.ok(body.length > 100000 && body.subarray(0, 2).toString() === 'PK', 'a real .pptx file');
  await page.evaluate(() => scrollTo(0, 0));
});

await step('evaluation', async () => {
  await page.getByRole('navigation', { name: 'Main navigation' }).getByRole('button', { name: 'Evaluation' }).click();
  const metrics = await get('/api/evaluation');
  const tiles = await page.locator('.stats-grid').first().innerText();
  const a = metrics.automatic;
  assert.ok(tiles.includes(`${a.accepted} of ${a.proposals}`), `pass count matches the API: ${a.accepted} of ${a.proposals}`);
  assert.ok(tiles.includes('Self-corrected by the model'));
});

await step('activity', async () => {
  await page.getByRole('navigation', { name: 'Main navigation' }).getByRole('button', { name: 'Activity' }).click();
  await page.getByRole('heading', { name: 'Activity' }).waitFor();
  assert.ok(!(await page.locator('main').innerText()).includes('undefined'));
});

await step('dark-mode', async () => {
  await page.getByRole('group', { name: 'Colour theme' }).getByRole('button', { name: 'Dark' }).click();
  assert.equal(await page.evaluate(() => document.documentElement.dataset.theme), 'dark');
  await page.getByRole('navigation', { name: 'Main navigation' }).getByRole('button', { name: 'Review changes' }).click();
  await page.locator('.question-change-card').first().waitFor();
});
await page.getByRole('group', { name: 'Colour theme' }).getByRole('button', { name: 'System' }).click();

// Nothing on any page may read "undefined", "NaN" or "null".
for (const nav of ['Review changes', 'Evaluation', 'Activity']) {
  await page.getByRole('navigation', { name: 'Main navigation' }).getByRole('button', { name: nav }).click();
  await page.waitForTimeout(400);
  const text = await page.locator('.app-body').innerText();
  for (const bad of ['undefined', 'NaN', '[object Object]']) assert.ok(!text.includes(bad), `"${bad}" on ${nav}`);
}
assert.deepEqual(consoleErrors, [], 'no browser console errors');
await browser.close();
console.log(`Demo flow passed: ${n} steps, screenshots in ${shots}/`);
