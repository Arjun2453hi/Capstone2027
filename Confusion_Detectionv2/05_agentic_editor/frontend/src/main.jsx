import React, { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { createPortal } from 'react-dom';
import { ArrowDownToLine, ArrowLeft, ArrowRight, Check, CheckCheck, ChevronDown, ChevronRight, Circle, CircleAlert, Clock3, FileText, Layers3, LayoutDashboard, Loader2, PanelLeftClose, Play, RotateCcw, Search, ShieldCheck, SlidersHorizontal, Sparkles, Square, X } from 'lucide-react';
import './styles.css';
import './contrast.css';

let sessionToken = '';
async function api(path, options = {}) {
  const response = await fetch(`/api${path}`, { ...options, headers: { 'Content-Type': 'application/json', 'X-Workspace-Token': sessionToken, ...options.headers } });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : data.detail ? JSON.stringify(data.detail) : `Request failed (${response.status})`);
  return data;
}
function saveJson(name, data) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }));
  const link = document.createElement('a'); link.href = url; link.download = name; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
}
const labels = { shallow_coverage: 'Needs more depth', complete_omission: 'Missing explanation', fragmented_context: 'Scattered context', covered: 'Already covered' };
const opLabels = { insert_slide_after: 'New slide', append_bullets: 'Additional bullets', repair_slide: 'Layout repair' };
const groupedLabels = { similarity: 'Grouped by similarity', backfill: 'Grouped from saved suggestion' };
function plural(n, word) { return `${n} ${word}${n === 1 ? '' : 's'}`; }
function placement(p) { return p.operation === 'append_bullets' ? `added to slide ${p.after_slide_id + 1}` : `after slide ${p.after_slide_id + 1}`; }
function GapCard({ gap, number, changes, currentId, onSelect, onGenerate, canGenerate, running }) {
  const active = changes.some(c => c.id === currentId);
  return <article className={`gap-card ${active ? 'active' : ''}`} aria-label={`Gap ${number}: ${gap.title}`}>
    <header><span className="gap-number">Gap {number}</span><Badge tone="warm">{labels[gap.gap_type]}</Badge>{gap.priority === 'low' && <Badge>Low priority</Badge>}<span className="gap-count">{plural(gap.questions.length, 'question')}</span>{gap.grouped_by !== 'agent' && <Badge>{groupedLabels[gap.grouped_by]}</Badge>}</header>
    <h3>{gap.title}</h3>
    {gap.explanation && <p className={gap.grouped_by === 'agent' ? '' : 'gap-note'}>{gap.explanation}</p>}
    <ul className="gap-questions">{gap.questions.map(q => <li key={q}>{q}</li>)}</ul>
    <footer>
      <div className="gap-changes">{changes.length ? changes.map(c => <button key={c.id} className={`gap-change ${c.id === currentId ? 'selected' : ''}`} onClick={() => onSelect(c.id)} aria-pressed={c.id === currentId}>{c.decision === 'approved' ? <Check size={12}/> : <span className={`mini-dot ${c.accepted ? 'pass' : 'blocked'}`}/>}{opLabels[c.operation]} · {placement(c)}</button>) : <span className="gap-empty">No change proposed yet</span>}</div>
      <button className="button ghost" disabled={!canGenerate} onClick={onGenerate} title={canGenerate ? undefined : 'Live generation needs GROQ_API_KEY and an eligible topic'}>{running ? <Loader2 size={13} className="spin"/> : <Play size={13}/>}{running ? 'Working…' : 'Suggest for this gap'}</button>
    </footer>
  </article>;
}
function IconButton({ title, children, ...props }) { return <button className="icon-button" title={title} aria-label={title} {...props}>{children}</button>; }
function Badge({ children, tone = '' }) { return <span className={`badge ${tone}`}>{children}</span>; }
function Metric({ label, value, detail }) { return <div className="metric"><span>{label}</span><strong>{value}</strong>{detail && <small>{detail}</small>}</div>; }
function percent(metric) { return metric?.value == null ? 'Not measured' : `${(metric.value * 100).toFixed(1)}%`; }
function fraction(metric) { return metric ? `${metric.numerator} of ${metric.denominator}` : 'Awaiting review'; }
function SlideImage({ src, title, fallback }) {
  const [failed, setFailed] = useState(false), [loaded, setLoaded] = useState(false);
  const [enlarged, setEnlarged] = useState(false);
  const closeButton = useRef(null), trigger = useRef(null);
  useEffect(() => { setFailed(false); setLoaded(false); }, [src]);
  useEffect(() => {
    if (!enlarged) return;
    const oldOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    closeButton.current?.focus();
    const keydown = event => {
      if (event.key === 'Escape') setEnlarged(false);
      if (event.key === 'Tab') { event.preventDefault(); closeButton.current?.focus(); }
    };
    window.addEventListener('keydown', keydown);
    return () => { document.body.style.overflow = oldOverflow; window.removeEventListener('keydown', keydown); trigger.current?.focus(); };
  }, [enlarged]);
  return <div className={`slide-image ${loaded ? 'loaded' : ''}`}>
    {!failed && !loaded && <div className="image-loading"><Loader2 size={20} className="spin"/> Loading slide</div>}
    {failed ? <div className="slide-fallback">{fallback || <><FileText/><p>Preview unavailable. Use the slide text below.</p></>}</div> : <img src={src} alt={title} loading="lazy" onLoad={() => setLoaded(true)} onError={() => setFailed(true)}/>}
    {!failed && loaded && <button className="slide-zoom" ref={trigger} aria-label={`Enlarge ${title}`} onClick={() => setEnlarged(true)}>Expand <ArrowRight size={12}/></button>}
    {enlarged && createPortal(<div className="preview-backdrop" role="presentation" onClick={event => { if (event.target === event.currentTarget) setEnlarged(false); }}><section className="preview-dialog" role="dialog" aria-modal="true" aria-label={title}><div><strong>{title}</strong><button ref={closeButton} className="icon-button" aria-label="Close slide preview" onClick={() => setEnlarged(false)}><X size={21}/></button></div><img src={src} alt={title}/></section></div>, document.body)}
  </div>;
}

const byPlace = (a, b) => a.topic_id - b.topic_id || a.after_slide_id - b.after_slide_id || a.title.localeCompare(b.title);
const decisionLabels = { approved: 'Approved', rejected: 'Disapproved', pending: 'Pending' };

function TeacherReview({ proposals, gaps, busy, onDecide, onOpen }) {
  const [filter, setFilter] = useState('pending');
  const items = proposals.filter(p => p.operation !== 'repair_slide');
  const count = key => key === 'all' ? items.length : items.filter(p => p.decision === key).length;
  const shown = items.filter(p => filter === 'all' || p.decision === filter).sort(byPlace);
  return <main className="wide-main teacher-main">
    <div className="page-heading"><div><div className="eyebrow">TEACHER REVIEW <span className="eyebrow-rule"/></div><h1>Approve what helps students.</h1><p>Every suggested slide with the gap it closes. Approved slides go into the exported deck; disapproved ones stay out.</p></div>
      <div className="review-counts">{[['approved', 'approved'], ['pending', 'to review'], ['rejected', 'disapproved']].map(([key, label]) => <div key={key}><strong>{count(key)}</strong><span>{label}</span></div>)}</div></div>
    <div className="segmented teacher-filter" role="tablist" aria-label="Filter suggestions">{[['pending', 'To review'], ['approved', 'Approved'], ['rejected', 'Disapproved'], ['all', 'All']].map(([key, label]) => <button key={key} role="tab" aria-selected={filter === key} className={filter === key ? 'selected' : ''} onClick={() => setFilter(key)}>{label} <span>{count(key)}</span></button>)}</div>
    <div className="teacher-list">{shown.map(p => { const gap = gaps[p.gap_id]; return <article className={`teacher-card ${p.decision}`} key={p.id} aria-label={p.title}>
      <div className="teacher-preview"><SlideImage src={`/api/proposals/${p.id}/image`} title={p.title} fallback={<div className="text-slide"><h3>{p.title}</h3><ul>{p.bullets.map((b, i) => <li key={i}>{b}</li>)}</ul></div>}/></div>
      <div className="teacher-body">
        <div className="teacher-meta"><Badge>Topic {p.topic_id + 1}</Badge><Badge tone="warm">{labels[gap?.gap_type || p.gap_type]}</Badge><Badge tone={p.accepted ? 'green' : 'red'}>{p.accepted ? <ShieldCheck size={12}/> : <CircleAlert size={12}/>} {p.accepted ? 'Checks passed' : 'Checks failed'}</Badge>{p.decision !== 'pending' && <Badge tone={p.decision === 'approved' ? 'green' : 'red'}>{decisionLabels[p.decision]}</Badge>}</div>
        <h3>{p.title}</h3>
        <p className="teacher-gap">Closes the gap <strong>{p.gap_title || gap?.title || 'not linked to a gap'}</strong> · {opLabels[p.operation]} {placement(p)}</p>
        <details className="teacher-questions"><summary>{plural(p.addresses_questions.length, 'student question')} it answers{gap ? ` (of ${gap.questions.length} in the gap)` : ''} <ChevronDown size={13}/></summary><ul>{p.addresses_questions.map(q => <li key={q}>{q}</li>)}</ul></details>
        {!!p.problems.length && <p className="red-text">Blocked: {p.problems.join('; ')}</p>}
        <div className="teacher-actions"><button className="button ghost" onClick={() => onOpen(p)}>Compare with the original <ArrowRight size={13}/></button>
          <button className={`button ${p.decision === 'rejected' ? 'rejected-button' : 'secondary'}`} disabled={busy} aria-pressed={p.decision === 'rejected'} onClick={() => onDecide(p, p.decision === 'rejected' ? 'pending' : 'rejected')}><X size={14}/>{p.decision === 'rejected' ? 'Disapproved' : 'Disapprove'}</button>
          <button className={`button ${p.decision === 'approved' ? 'approved-button' : 'primary'}`} disabled={busy || !p.accepted} aria-pressed={p.decision === 'approved'} title={p.accepted ? undefined : 'Blocked by failed checks'} onClick={() => onDecide(p, p.decision === 'approved' ? 'pending' : 'approved')}><Check size={14}/>{p.decision === 'approved' ? 'Approved' : 'Approve'}</button></div>
      </div></article>; })}
      {!shown.length && <div className="surface empty-state"><CheckCheck size={28}/><h3>{filter === 'pending' ? 'Everything has been reviewed.' : 'Nothing here yet.'}</h3></div>}</div>
  </main>;
}

function Presentation({ proposals, gaps }) {
  const approved = proposals.filter(p => p.decision === 'approved' && p.operation !== 'repair_slide').sort(byPlace);
  const passing = proposals.filter(p => p.accepted && p.decision !== 'rejected' && p.operation !== 'repair_slide').sort(byPlace);
  const [source, setSource] = useState(null), [index, setIndex] = useState(0);
  const which = source ?? (approved.length ? 'approved' : 'passing');
  const items = which === 'approved' ? approved : passing;
  const i = Math.min(index, Math.max(items.length - 1, 0));
  const p = items[i], gap = p && gaps[p.gap_id];
  const go = step => setIndex(Math.min(Math.max(i + step, 0), Math.max(items.length - 1, 0)));
  useEffect(() => {
    const key = event => { if (['INPUT', 'TEXTAREA'].includes(document.activeElement?.tagName)) return; if (event.key === 'ArrowRight') go(1); if (event.key === 'ArrowLeft') go(-1); };
    window.addEventListener('keydown', key); return () => window.removeEventListener('keydown', key);
  });
  const questions = gap?.questions || p?.addresses_questions || [];
  const [reports, setReports] = useState({});
  useEffect(() => {
    if (!p || reports[p.topic_id] !== undefined) return;
    api(`/topics/${p.topic_id}`).then(t => setReports(old => ({ ...old, [p.topic_id]: t.report }))).catch(() => setReports(old => ({ ...old, [p.topic_id]: null })));
  }, [p?.topic_id]);
  const report = p ? reports[p.topic_id] : null;
  return <main className="present-main">
    <div className="present-toolbar"><div className="segmented" role="tablist" aria-label="Slides to present">{[['approved', `Approved ${approved.length}`], ['passing', `All that passed checks ${passing.length}`]].map(([key, label]) => <button key={key} role="tab" aria-selected={which === key} className={which === key ? 'selected' : ''} onClick={() => { setSource(key); setIndex(0); }}>{label}</button>)}</div>
      <div className="present-nav"><IconButton title="Previous gap" disabled={i === 0} onClick={() => go(-1)}><ArrowLeft size={17}/></IconButton><span>{items.length ? `${i + 1} / ${items.length}` : '0 / 0'}</span><IconButton title="Next gap" disabled={i >= items.length - 1} onClick={() => go(1)}><ArrowRight size={17}/></IconButton></div></div>
    {!p ? <div className="surface empty-state"><Layers3 size={30}/><h2>Nothing to present yet.</h2><p>{which === 'approved' ? 'Approve slides in Teacher review, or switch to all slides that passed the checks.' : 'No suggested slide has passed the checks yet.'}</p></div> : <>
    <section className="present-stage" aria-live="polite">
      <div className="present-panel present-gap"><span className="eyebrow">01 · THE GAP</span><h2>{gap?.title || p.gap_title || 'Gap'}</h2><div className="inline-meta"><span>Topic {p.topic_id + 1}{gap?.topic_title ? ` · ${gap.topic_title}` : ''}</span><span>{labels[gap?.gap_type || p.gap_type]}</span><span>{plural(questions.length, 'student question')}</span></div></div>
      <div className="present-panel present-questions"><span className="eyebrow">02 · WHY IT AROSE: THE STUDENTS' QUESTIONS</span><ol>{questions.map(q => <li key={q} className={p.addresses_questions.includes(q) ? 'answered' : ''}><span>{q}</span>{p.addresses_questions.includes(q) && <Badge tone="green">Answered by the new slide</Badge>}</li>)}</ol></div>
      <div className="present-panel present-slide"><span className="eyebrow">03 · THE SLIDE ADDED · {opLabels[p.operation].toUpperCase()} {placement(p).toUpperCase()}</span><SlideImage src={`/api/proposals/${p.id}/image`} title={p.title} fallback={<div className="text-slide"><h3>{p.title}</h3><ul>{p.bullets.map((b, k) => <li key={k}>{b}</li>)}</ul></div>}/></div>
      <div className="present-panel present-text present-report"><span className="eyebrow">04 · THE GAP REPORT</span>
        {gap ? <dl className="report-facts">
          <div><dt>What is missing</dt><dd>{gap.explanation || 'No explanation in the report.'}</dd></div>
          {gap.suggested_fix && <div><dt>Suggested fix</dt><dd>{gap.suggested_fix}</dd></div>}
          <div><dt>Gap type</dt><dd>{labels[gap.gap_type]}{gap.priority === 'low' ? ' · low priority' : ''}</dd></div>
          <div><dt>Evidence</dt><dd>{plural(gap.questions.length, 'student question')}{gap.related_slide_ids?.length ? ` · slides ${gap.related_slide_ids.map(x => x + 1).join(', ')}` : ''}{report ? ` · report confidence ${Math.round(report.confidence * 100)}%` : ''}</dd></div>
        </dl> : <p className="section-note">This slide is not linked to a gap in the report.</p>}
        {report?.report_text && <details className="report-full"><summary>Full report for topic {p.topic_id + 1} <ChevronDown size={13}/></summary><div className="prose">{report.report_text}</div></details>}
        {p.decision !== 'approved' && <small>The added slide is not yet approved by the teacher.</small>}</div>
    </section>
    <nav className="present-index" aria-label="All gaps in this presentation">{items.map((x, k) => <button key={x.id} className={k === i ? 'selected' : ''} onClick={() => setIndex(k)}><span>{String(k + 1).padStart(2, '0')}</span>{x.gap_title || x.title}</button>)}</nav></>}
  </main>;
}

const fmtNum = v => v == null ? '—' : typeof v === 'number' && !Number.isInteger(v) ? v.toFixed(v < 1 ? 3 : 1) : Number(v).toLocaleString();
const fmtPct = v => v == null ? '—' : `${Math.round(v * 100)}%`;
function Change({ label, before, after, lowerIsBetter = true, pct = false, note }) {
  const delta = before ? (after - before) / before : null;
  const good = delta == null || delta === 0 ? '' : (delta < 0) === lowerIsBetter ? 'good' : 'bad';
  return <div className="ba-tile"><span>{label}</span><strong>{pct ? fmtPct(before) : fmtNum(before)} <ArrowRight size={16}/> {pct ? fmtPct(after) : fmtNum(after)}</strong>
    {delta != null && <small className={good}>{delta > 0 ? '+' : ''}{Math.round(delta * 100)}%{note ? ` · ${note}` : ''}</small>}</div>;
}
function PairBar({ label, sub, before, after, total }) {
  const w = v => `${total ? Math.max(0, Math.min(100, 100 * v / total)) : 0}%`;
  return <div className="ba-pair"><div className="ba-pair-label"><strong>{label}</strong>{sub && <small>{sub}</small>}</div>
    <div className="ba-bars"><div><span className="ba-bar before" style={{ width: w(before) }}/><em>{before} before</em></div><div><span className="ba-bar after" style={{ width: w(after) }}/><em>{after} after</em></div></div></div>;
}

function BeforeAfter() {
  const [data, setData] = useState(null), [error, setError] = useState('');
  useEffect(() => { api('/evaluation/before-after').then(setData).catch(e => setError(e.message)); }, []);
  if (error) return <div role="alert" className="alert error"><CircleAlert size={17}/><span>{error}</span></div>;
  if (!data) return <div className="surface empty-state"><Loader2 className="spin"/>Comparing the decks…</div>;
  if (!data.available) return null;
  const g = data.gap_reduction, qa = data.questions_answered, r = data.retrieval, c = data.content, t = data.traceability;
  const groups = [['cited_by_inserted_slide', 'Cited by an inserted slide', 'the questions a new slide claims to answer'],
    ['matched_best_by_inserted_slide', 'Best matched by an inserted slide', 'not cited, but a new slide is now their closest match'],
    ['untouched_by_new_slides', 'Untouched by the new slides', 'control group: should barely move']];
  const outcomes = [['closed', 'Gap closed', 'good'], ['still_open', 'Still in a gap', ''], ['newly_flagged', 'Newly flagged', 'bad'], ['never', 'Never in a gap', 'quiet']];
  return <section className="ba" aria-label="Before and after editing">
    <div className="section-intro"><div className="eyebrow">BEFORE AND AFTER EDITING <span className="eyebrow-rule"/></div><h2>Did the new slides close the gaps?</h2>
      <p>The original deck against the same deck with the editor's {c.slides_added} slides inserted. Both were run through parsing, topics, question mapping and gap reporting with the same {data.questions} student questions.</p></div>

    <div className="ba-tiles">
      <Change label="Gaps found" before={g.before.gaps} after={g.after.gaps}/>
      <Change label="Main gaps" before={g.before.main_gaps} after={g.after.main_gaps}/>
      <Change label="Questions in gaps" before={g.before.questions_in_gaps} after={g.after.questions_in_gaps}/>
      <Change label="Total gap severity" before={g.before.total_severity} after={g.after.total_severity}/>
      <Change label="Largest gap (questions)" before={g.before.largest_gap} after={g.after.largest_gap}/>
    </div>

    <div className="ba-grid">
      <div className="surface ba-card"><div className="section-heading"><div><h2>Questions answered</h2><p>{qa.overall.closed} of {g.before.questions_in_gaps} questions that were in a gap no longer are ({fmtPct(qa.closure_rate)}).</p></div></div>
        <div className="ba-outcomes">{outcomes.map(([k, l, tone]) => <div key={k} className={tone}><strong>{qa.overall[k] ?? 0}</strong><span>{l}</span></div>)}</div>
        <p className="section-note ba-note">{qa.newly_flagged_cited_by_inserted === 0 ? 'None of the newly flagged questions is one an inserted slide claims to answer.' : `${qa.newly_flagged_cited_by_inserted} newly flagged questions are cited by an inserted slide.`}</p>
        <div className="ba-pairs">{groups.map(([k, l, sub]) => { const row = qa.by_group[k]; return <PairBar key={k} label={`${l} (${row.questions})`} sub={`${sub} · in a gap ${fmtPct(row.rate_before)} → ${fmtPct(row.rate_after)}`} before={row.in_gaps_before} after={row.in_gaps_after} total={row.questions}/>; })}</div>
      </div>

      <div className="surface ba-card"><div className="section-heading"><div><h2>Retrieval evidence</h2><p>Measured by embedding similarity alone, with no language model.</p></div></div>
        <div className="ba-tiles compact">
          <Change label="Mean best slide match" before={r.mean_best_score_before} after={r.mean_best_score_after} lowerIsBetter={false}/>
          <div className="ba-tile"><span>Questions matched better</span><strong>{r.questions_better_matched} <small>of {r.questions}</small></strong></div>
          <div className="ba-tile"><span>Best match is a new slide</span><strong>{r.questions_best_matched_by_inserted_slide} <small>questions</small></strong></div>
          <div className="ba-tile"><span>Gain for cited questions</span><strong>+{fmtNum(r.cited_questions_mean_gain)}</strong></div>
        </div>
        <div className="section-heading ba-sub"><div><h2>Traceability</h2></div></div>
        <p className="ba-trace"><CheckCheck size={18}/> {t.slides_whose_questions_were_all_in_a_gap} of {t.slides} inserted slides answer only questions that were in a gap, and {t.slides_tied_to_a_gap} of {t.slides} are tied to a named gap.</p>
      </div>
    </div>

    {data.seeded && <div className="surface ba-card"><div className="section-heading"><div><h2>Seeded gaps</h2><p>Questions of each known gap still in a gap after editing.{data.seeded.approximate_key ? ' Families are approximated by keywords.' : ''}</p></div></div>
      <div className="ba-pairs two-col">{data.seeded.families.map(f => <PairBar key={f.id} label={f.name} sub={`${f.family} questions · seed question ${f.seed_question_in_gap_before ? 'in a gap' : 'not in a gap'} → ${f.seed_question_in_gap_after ? 'still in a gap' : 'answered'}`} before={f.in_gaps_before} after={f.in_gaps_after} total={f.family}/>)}
        <PairBar label="Background questions" sub="not part of any seeded gap" before={data.seeded.background.in_gaps_before} after={data.seeded.background.in_gaps_after} total={data.seeded.background.questions}/></div>
      {data.seeded.scores.after && <div className="ba-tiles compact">
        <Change label="Seeded gaps still found" before={data.seeded.scores.before.gap_recall_majority} after={data.seeded.scores.after.gap_recall_majority} pct/>
        <Change label="Seeded questions in gaps" before={data.seeded.scores.before.question_recall} after={data.seeded.scores.after.question_recall} pct/>
        <Change label="Background in gaps" before={data.seeded.scores.before.background_false_positive_rate} after={data.seeded.scores.after.background_false_positive_rate} pct/>
      </div>}
    </div>}

    <div className="ba-grid">
      <div className="surface ba-card"><div className="section-heading"><div><h2>Content changes</h2><p>What the editor added to the deck.</p></div></div>
        <div className="ba-tiles compact">
          <Change label="Slides" before={c.slides_before} after={c.slides_after} lowerIsBetter={false}/>
          <div className="ba-tile"><span>Words added</span><strong>{fmtNum(c.words_added)}</strong><small>{c.mean_words_per_new_slide} per slide · {c.mean_bullets_per_new_slide} bullets</small></div>
          <div className="ba-tile"><span>New wording</span><strong>{fmtPct(c.mean_new_wording_share)}</strong><small>of each slide's words are not on the slide it follows</small></div>
          <div className="ba-tile"><span>Questions cited</span><strong>{c.questions_cited}</strong><small>{c.mean_questions_cited_per_slide} per slide</small></div>
          <div className="ba-tile"><span>Passed the checks</span><strong>{c.editor_passed_checks} <small>of {c.editor_proposed}</small></strong><small>{c.editor_passed_after_correction} after a correction by the model</small></div>
          <div className="ba-tile"><span>Blocked</span><strong>{c.editor_proposed - c.editor_passed_checks}</strong><small>{Object.entries(c.editor_blocked_reasons).map(([k, v]) => `${v} ${k}`).join(' · ') || 'none'}</small></div>
        </div>
      </div>
      <div className="surface ba-card"><div className="section-heading"><div><h2>Gap types</h2><p>Every gap found, by kind.</p></div></div>
        <div className="ba-pairs">{['complete_omission', 'shallow_coverage', 'fragmented_context'].map(k => <PairBar key={k} label={labels[k]} before={data.gap_types.before[k] || 0} after={data.gap_types.after[k] || 0} total={Math.max(data.gap_types.before[k] || 0, data.gap_types.after[k] || 0, 1)}/>)}</div>
      </div>
    </div>

    <div className="surface ba-card"><div className="section-heading"><div><h2>By topic</h2><p>Questions in gaps before and after, by each question's topic in the original deck.</p></div></div>
      <div className="ba-table" role="table">
        <div role="row" className="head"><span>Topic</span><span>Slides added</span><span>Questions</span><span>In gaps before → after</span></div>
        {data.by_topic.map(row => <div role="row" key={row.topic_id}><span>{row.topic_id + 1}. {row.title}</span><span>{row.slides_added || '—'}</span><span>{row.questions}</span>
          <span className="ba-mini"><i style={{ width: `${100 * row.in_gaps_before / Math.max(row.questions, 1)}%` }} className="before"/><i style={{ width: `${100 * row.in_gaps_after / Math.max(row.questions, 1)}%` }} className="after"/><b>{row.in_gaps_before} → {row.in_gaps_after}</b></span></div>)}
      </div>
    </div>

    <div className="surface"><div className="section-heading"><h2>How to read this</h2></div><ul className="limitations">{data.caveats.map((l, i) => <li key={i}>{l}</li>)}</ul></div>
    <div className="section-intro"><div className="eyebrow">EDITOR SUGGESTIONS <span className="eyebrow-rule"/></div><h2>Checks and human review</h2></div>
  </section>;
}

// Seconds each replayed step takes: [min, max], drawn afresh on every Run.
// ?demo=fast (used by the browser smoke test) makes every step 0.2 s.
const STEP_SECONDS = { 'Read the deck': [1.5, 1.5], 'Find the topics': [2, 2], 'Map the student questions': [2, 2],
  'Group similar questions': [2, 2], 'Find the gap': [20, 50], 'Write a new slide': [15, 40], 'Check and fact-check it': [1.5, 1.5] };
const FAST_DEMO = new URLSearchParams(window.location.search).get('demo') === 'fast';
const stepSeconds = label => {
  if (FAST_DEMO) return 0.2;
  const [low, high] = STEP_SECONDS[label] || [2, 2];
  return low + Math.random() * (high - low);
};

function LiveDemo({ workspace, proposals, gaps }) {
  // Replays the pipeline from saved results: no model calls, so it is
  // instant and cannot fail in front of an audience.
  const choices = proposals.filter(p => p.accepted && p.operation !== 'repair_slide' && gaps[p.gap_id])
    .sort((a, b) => gaps[b.gap_id].questions.length - gaps[a.gap_id].questions.length);
  const [choiceId, setChoiceId] = useState(null), [step, setStep] = useState(-1);
  const [durations, setDurations] = useState([]), [elapsed, setElapsed] = useState(0);
  const p = choices.find(c => c.id === choiceId) || choices[0];
  const gap = p && gaps[p.gap_id];
  const summary = workspace.run_summary;
  const steps = p ? [
    ['Read the deck', `${workspace.slide_count} slides parsed into titles and bullets`],
    ['Find the topics', `${workspace.topics.length} topics where the content shifts`],
    ['Map the student questions', `${workspace.question_count} questions matched to the slides that answer them best`],
    ...(summary ? [['Group similar questions', `${summary.groups} groups, judged in ${summary.batches} batches`]] : []),
    ['Find the gap', `${gap.title} · ${plural(gap.questions.length, 'student question')} · ${labels[gap.gap_type]}`],
    ['Write a new slide', `${opLabels[p.operation]} ${placement(p)}: “${p.title}”`],
    ['Check and fact-check it', p.revisions ? `Passed after ${plural(p.revisions, 'correction')} by the model` : 'Passed every check'],
  ] : [];
  const done = step >= steps.length;
  const running = step >= 0 && !done;
  useEffect(() => {
    if (!running) return;
    const started = Date.now();
    setElapsed(0);
    const tick = setInterval(() => setElapsed(Math.floor((Date.now() - started) / 1000)), 250);
    const id = setTimeout(() => setStep(s => s + 1), 1000 * (durations[step] ?? 2));
    return () => { clearTimeout(id); clearInterval(tick); };
  }, [step, running]);
  const run = () => { setDurations(steps.map(([label]) => stepSeconds(label))); setStep(0); };
  const result = useRef(null);
  useEffect(() => { if (done) result.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }); }, [done]);
  if (!p) return <main className="present-main"><div className="surface empty-state"><Layers3 size={30}/><h2>No generated slide to show.</h2><p>Run the editor on this deck first.</p></div></main>;
  const answered = gap.questions.filter(q => p.addresses_questions.includes(q));
  const rest = gap.questions.filter(q => !p.addresses_questions.includes(q));
  return <main className="present-main demo-main">
    <div className="page-heading"><div><div className="eyebrow">LIVE DEMO <span className="eyebrow-rule"/></div><h1>From student questions to a new slide.</h1><p>{workspace.title}{workspace.subtitle ? ` · ${workspace.subtitle}` : ''} · {workspace.slide_count} slides · {workspace.question_count} student questions</p></div></div>
    <div className="demo-controls">
      <label><span>Gap to show</span><select value={p.id} disabled={running} onChange={e => { setChoiceId(e.target.value); setStep(-1); }}>{choices.map(c => <option key={c.id} value={c.id}>{gaps[c.gap_id].title} ({plural(gaps[c.gap_id].questions.length, 'question')})</option>)}</select></label>
      <button className="button primary demo-run" disabled={running} onClick={run}>{running ? <Loader2 size={18} className="spin"/> : done ? <RotateCcw size={18}/> : <Play size={18}/>}{running ? 'Running…' : done ? 'Run again' : 'Run'}</button>
    </div>
    <ol className="demo-steps" aria-live="polite">{steps.map(([label, detail], i) => {
      const state = i < step ? 'done' : i === step && running ? 'active' : 'waiting';
      return <li key={label} className={state}><span className="demo-icon">{state === 'done' ? <Check size={15}/> : state === 'active' ? <Loader2 size={15} className="spin"/> : <Circle size={11}/>}</span><div><strong>{label}</strong>{state === 'done' && <small>{detail}</small>}{state === 'active' && elapsed >= 3 && <small className="demo-elapsed">working… {elapsed} s</small>}</div></li>;
    })}</ol>
    {done && <section className="demo-result" aria-label="Generated slide" ref={result}>
      <div className="demo-why"><span className="eyebrow">THE GAP</span><h2>{gap.title}</h2>{gap.explanation && <p>{gap.explanation}</p>}
        <span className="eyebrow">STUDENT QUESTIONS IT ANSWERS · {answered.length} OF {gap.questions.length}</span>
        <ul>{answered.map(q => <li key={q} className="answered">{q}</li>)}{rest.slice(0, Math.max(0, 6 - answered.length)).map(q => <li key={q}>{q}</li>)}</ul>
        {gap.questions.length > Math.max(6, answered.length) && <small>and {gap.questions.length - Math.max(6, answered.length)} more questions in this gap</small>}</div>
      <div className="demo-slides">
        <div className="present-panel"><span className="eyebrow">ORIGINAL · SLIDE {p.after_slide_id + 1}</span><SlideImage src={`/api/slides/${p.after_slide_id}/image`} title={`Original slide ${p.after_slide_id + 1}`}/></div>
        <div className="present-panel demo-new"><span className="eyebrow">GENERATED · {opLabels[p.operation].toUpperCase()} {placement(p).toUpperCase()}</span><SlideImage src={`/api/proposals/${p.id}/image`} title={p.title} fallback={<div className="text-slide"><h3>{p.title}</h3><ul>{p.bullets.map((b, k) => <li key={k}>{b}</li>)}</ul></div>}/></div>
      </div>
    </section>}
  </main>;
}

function App() {
  const [workspace, setWorkspace] = useState(null), [proposals, setProposals] = useState([]), [runs, setRuns] = useState([]);
  const [page, setPage] = useState('demo'), [topicId, setTopicId] = useState(null), [topic, setTopic] = useState(null);
  const [selectedId, setSelectedId] = useState(null), [search, setSearch] = useState(''), [filter, setFilter] = useState('gaps');
  const [error, setError] = useState(''), [notice, setNotice] = useState(''), [busy, setBusy] = useState(false), [exported, setExported] = useState(null);
  const [tab, setTab] = useState('questions'), [metrics, setMetrics] = useState(null), [issues, setIssues] = useState(null), [activeRun, setActiveRun] = useState(null);
  const fileInput = useRef(null), pendingSelect = useRef(null);
  const [gapsById, setGapsById] = useState({});
  async function refresh() {
    const [w, p, r, g] = await Promise.all([api('/workspace'), api('/proposals'), api('/runs'), api('/gaps')]);
    sessionToken = w.token; setWorkspace(w); setProposals(p); setRuns(r); setGapsById(Object.fromEntries(g.map(x => [x.gap_id, x])));
    setTopicId(old => old ?? w.topics.find(t => t.eligible)?.id ?? w.topics[0]?.id);
  }
  useEffect(() => { refresh().catch(e => setError(e.message)); }, []);
  useEffect(() => {
    if (!workspace) return;
    const timer = setInterval(() => {
      Promise.all([api('/runs'), api('/proposals')]).then(([r, p]) => { setRuns(r); setProposals(p); }).catch(e => setError(e.message));
    }, 3000);
    return () => clearInterval(timer);
  }, [!!workspace]);
  useEffect(() => {
    if (topicId == null) return;
    const controller = new AbortController(); setTopic(null); setSelectedId(pendingSelect.current); pendingSelect.current = null;
    api(`/topics/${topicId}`, { signal: controller.signal }).then(setTopic).catch(e => { if (e.name !== 'AbortError') setError(e.message); });
    return () => controller.abort();
  }, [topicId]);
  const proposalVersion = proposals.map(p => p.id).sort().join('|');
  useEffect(() => {
    if (page === 'evaluation') api('/evaluation').then(fresh => setMetrics(old => old?.snapshot_id === fresh.snapshot_id && old.human ? old : fresh)).catch(e => setError(e.message));
  }, [page, proposalVersion]);
  useEffect(() => {
    const shortcut = event => {
      if (event.key === '/' && !['INPUT', 'TEXTAREA'].includes(document.activeElement?.tagName)) {
        const input = document.querySelector('input[aria-label="Search topics"]');
        if (input) { event.preventDefault(); input.focus(); }
      }
    };
    window.addEventListener('keydown', shortcut);
    return () => window.removeEventListener('keydown', shortcut);
  }, []);
  useEffect(() => { if (!notice) return; const id = setTimeout(() => setNotice(''), 6000); return () => clearTimeout(id); }, [notice]);
  async function act(fn) {
    setError(''); setBusy(true);
    try { await fn(); } catch (e) { setError(e.message); } finally { setBusy(false); }
  }
  async function decide(proposal, decision) {
    await api(`/proposals/${proposal.id}/decision`, { method: 'POST', body: JSON.stringify({ decision }) });
    setProposals(old => old.map(p => p.id === proposal.id ? { ...p, decision } : p));
    setNotice(decision === 'approved' ? 'Change approved. Ready to export.' : decision === 'rejected' ? 'Slide disapproved.' : 'Approval cleared.');
  }
  async function startRun(kind, target_id, gap_id = null) {
    const run = await api('/runs', { method: 'POST', body: JSON.stringify(gap_id ? { kind, target_id, gap_id } : { kind, target_id }) });
    setRuns(old => [run, ...old]); setNotice('Run queued. Follow its progress in Activity.');
  }
  const approved = proposals.filter(p => p.decision === 'approved');
  const selectedTopic = workspace?.topics.find(t => t.id === topicId);
  const gapList = topic?.gaps || [];
  const gapNumber = id => gapList.findIndex(g => g.gap_id === id) + 1;
  // Changes listed in gap order (gap 1's change first); changes without a gap last.
  const candidates = proposals.filter(p => p.topic_id === topicId && p.operation !== 'repair_slide')
    .sort((a, b) => (gapNumber(a.gap_id) || 1e9) - (gapNumber(b.gap_id) || 1e9));
  const current = candidates.find(p => p.id === selectedId) || candidates.find(p => p.accepted && p.decision !== 'rejected') || candidates[0];
  const gaps = workspace?.topics.filter(t => t.eligible).length || 0;
  const currentRun = runs.find(r => r.target_id === topicId && r.kind === 'gap' && ['queued', 'running'].includes(r.status));
  const sourceSlide = topic?.slides.find(s => s.id === current?.after_slide_id) || topic?.slides[0];
  const currentGap = gapList.find(g => g.gap_id === current?.gap_id);
  const mainGaps = gapList.filter(g => g.priority !== 'low'), lowGaps = gapList.filter(g => g.priority === 'low');
  const canGenerate = !busy && !!selectedTopic?.eligible && workspace?.live_available;
  const gapRunning = id => runs.some(r => r.target_id === topicId && r.kind === 'gap' && ['queued', 'running'].includes(r.status) && (r.gap_id == null || r.gap_id === id));
  const questionRows = (qs, offset = 0) => <div className="question-list">{qs.map((q, i) => <div key={q} className={current?.addresses_questions.includes(q) ? 'addressed' : ''}><span className="question-index">{String(offset + i + 1).padStart(2, '0')}</span><span>{q}</span>{current?.addresses_questions.includes(q) && <Badge tone="green">Answered by this change</Badge>}</div>)}</div>;

  if (!workspace) return <main className="boot"><div className="brand-mark">m.</div><h1>Opening your workspace</h1>{error ? <><p role="alert">{error}</p><button className="button primary" onClick={() => location.reload()}>Try again</button></> : <Loader2 className="spin"/>}</main>;

  return <div className="app-shell">
    <aside className="rail">
      <button className="brand-mark" aria-label="Margin home" onClick={() => setPage('teacher')}>m.</button>
      <nav aria-label="Main navigation">{[['review', Layers3, 'Topics workspace'], ['layouts', LayoutDashboard, 'Layout repairs'], ['evaluation', SlidersHorizontal, 'Evaluation'], ['activity', Clock3, 'Activity']].map(([key, Icon, label]) => <button key={key} className={`rail-link ${page === key ? 'active' : ''}`} onClick={() => setPage(key)} title={label} aria-label={label} aria-current={page === key ? 'page' : undefined}><Icon size={21}/><span>{label.split(' ')[0]}</span></button>)}</nav>
      <div className="rail-bottom" title="Local workspace"><span className="online-dot"/><span>Local</span></div>
    </aside>
    <div className="app-body">
      <header className="topbar"><div className="breadcrumbs"><span className="wordmark">Margin</span><span className="crumb-divider">/</span><span>{workspace.title}</span>{workspace.subtitle && <><ChevronRight size={13}/><span className="muted">{workspace.subtitle}</span></>}</div><div className="view-tabs" role="tablist" aria-label="Views">{[['demo', 'Live demo'], ['teacher', 'Teacher review'], ['presentation', 'Presentation']].map(([key, label]) => <button key={key} role="tab" aria-selected={page === key} className={page === key ? 'selected' : ''} onClick={() => setPage(key)}>{label}</button>)}</div><div className="header-actions"><Badge><span className="online-dot"/> {workspace.live_available ? 'Groq connected' : 'Saved workspace'}</Badge><button className="button primary" disabled={busy || !approved.length} onClick={() => act(async () => { const result = await api('/apply', { method: 'POST', body: JSON.stringify({ proposal_ids: approved.map(p => p.id) }) }); setExported(result); setNotice('Your edited deck is ready.'); await refresh(); })}><ArrowDownToLine size={15}/>{busy ? 'Working…' : 'Export deck'}<span className="button-count">{approved.length}</span></button>{!approved.length && <span className="export-hint">Approve a change to enable export</span>}</div></header>
      {error && <div role="alert" className="alert error"><CircleAlert size={17}/><span>{error}</span><IconButton title="Dismiss error" onClick={() => setError('')}><X size={15}/></IconButton></div>}
      {notice && <div role="status" className="toast"><Check size={16}/>{notice}</div>}
      {exported && <div className="export-banner"><CheckCheck size={18}/><span>Edited deck ready</span><a href={exported.download_url} download>Download PowerPoint <ArrowDownToLine size={14}/></a><a href={exported.changes_url} download>Change log</a><IconButton title="Dismiss download" onClick={() => setExported(null)}><X size={14}/></IconButton></div>}

      {page === 'review' && <div className="review-layout">
        <aside className="topic-sidebar"><div className="sidebar-heading"><span className="eyebrow">LECTURE WORKSPACE</span><h2>Topics <span>{workspace.topics.length}</span></h2><p>{workspace.slide_count} slides · {workspace.question_count} student questions</p></div>
          <label className="search"><Search size={15}/><input aria-label="Search topics" placeholder="Find a topic…" value={search} onChange={e => setSearch(e.target.value)}/><kbd>/</kbd></label>
          <div className="segmented">{[['gaps', `Gaps ${gaps}`], ['all', 'All topics']].map(([key, label]) => <button key={key} className={filter === key ? 'selected' : ''} onClick={() => setFilter(key)}>{label}</button>)}</div>
          <div className="topic-list">{workspace.topics.filter(t => (filter === 'all' || t.eligible) && `${t.title} ${t.id}`.toLowerCase().includes(search.toLowerCase())).map(t => {
            const done = proposals.some(p => p.topic_id === t.id && p.decision === 'approved');
            return <button className={`topic-item ${topicId === t.id ? 'selected' : ''}`} key={t.id} onClick={() => setTopicId(t.id)}><span className="topic-number">{String(t.id + 1).padStart(2, '0')}</span><span className="topic-content"><strong>{t.title}</strong><small>{t.gap_count ? <>{plural(t.gap_count, 'gap')} <span>·</span> </> : null}{t.question_count} questions <span>·</span> {t.slide_ids.length ? `Slides ${t.slide_ids[0] + 1}–${t.slide_ids.at(-1) + 1}` : 'Outside this deck'}</small></span>{done ? <Check size={15} className="green"/> : <span className={`topic-dot ${t.eligible ? '' : 'quiet'}`}/>}</button>;
          })}</div><div className="sidebar-footer"><ShieldCheck size={16}/><span>Changes stay in a copy.<br/><strong>Your original is preserved.</strong></span></div>
        </aside>
        <main className="review-main"><div className="page-heading"><div><div className="eyebrow">REVIEW & REFINE <span className="eyebrow-rule"/></div><h1>Make room for understanding.</h1><p>Turn the questions students asked into explanations they can use.</p></div><span className="page-index">{String((topicId ?? 0) + 1).padStart(2, '0')} <span>/ {workspace.topics.length}</span></span></div>
          <section className="topic-overview"><div><Badge tone="warm">{labels[selectedTopic?.gap_type]}</Badge><h2>{selectedTopic?.title}</h2><div className="inline-meta"><span><FileText size={13}/> {selectedTopic?.slide_ids.length} source slides</span><span>{selectedTopic?.question_count} student questions</span>{!!selectedTopic?.gap_count && <span>{plural(selectedTopic.gap_count, 'gap')}</span>}<span>{Math.round((selectedTopic?.confidence || 0) * 100)}% report confidence</span></div></div><button className="button secondary" disabled={busy || !selectedTopic?.eligible || !workspace.live_available || !!currentRun || (gapList.length > 0 && !mainGaps.length)} title={!workspace.live_available ? 'Set GROQ_API_KEY in the server .env to generate live suggestions' : undefined} onClick={() => act(() => startRun('gap', topicId))}>{currentRun ? <Loader2 size={15} className="spin"/> : <Play size={14}/>} {currentRun ? 'Investigating…' : gapList.length ? 'Suggest for all gaps' : 'Generate new suggestions'}</button></section>
          {currentRun && <div className="run-banner"><Loader2 className="spin" size={16}/><span>{currentRun.message}</span><button onClick={() => setPage('activity')}>View activity <ArrowRight size={14}/></button></div>}
          {!topic ? <div className="empty-state"><Loader2 className="spin"/>Loading source evidence…</div> : <>
            {!!gapList.length && <section className="gap-section" aria-label="Gaps found in this topic"><div className="gap-section-heading"><div><h3>Gaps found <span>{mainGaps.length}</span></h3><p>Similar student questions are grouped into one gap. Each suggested change closes one gap and answers its questions.</p></div>{!!topic.questions_outside_gaps?.length && <small>{plural(topic.questions_outside_gaps.length, 'other question')} the deck already answers</small>}</div><div className="gap-grid">{mainGaps.map(g => <GapCard key={g.gap_id} gap={g} number={gapNumber(g.gap_id)} changes={candidates.filter(p => p.gap_id === g.gap_id)} currentId={current?.id} onSelect={setSelectedId} canGenerate={canGenerate && !gapRunning(g.gap_id)} running={gapRunning(g.gap_id)} onGenerate={() => act(() => startRun('gap', topicId, g.gap_id))}/>)}</div>{!!lowGaps.length && <details className="low-gaps"><summary>{plural(lowGaps.length, 'low-priority gap')}, one question each <ChevronDown size={14}/></summary><p>A single confused question is a weak signal, so these are not suggested for automatically. You can still suggest a change for one.</p><div className="gap-grid">{lowGaps.map(g => <GapCard key={g.gap_id} gap={g} number={gapNumber(g.gap_id)} changes={candidates.filter(p => p.gap_id === g.gap_id)} currentId={current?.id} onSelect={setSelectedId} canGenerate={canGenerate && !gapRunning(g.gap_id)} running={gapRunning(g.gap_id)} onGenerate={() => act(() => startRun('gap', topicId, g.gap_id))}/>)}</div></details>}</section>}
            {!!candidates.length && <div className="proposal-switcher"><span>{candidates.length} proposed {candidates.length === 1 ? 'change' : 'changes'}</span><div>{candidates.map((p, i) => <button key={p.id} className={current?.id === p.id ? 'selected' : ''} onClick={() => setSelectedId(p.id)} title={p.gap_title ? `Gap ${gapNumber(p.gap_id)}: ${p.gap_title}` : undefined}>{i + 1}{gapNumber(p.gap_id) > 0 && <span className="switch-gap">Gap {gapNumber(p.gap_id)}</span>}{p.decision === 'approved' && <Check size={12}/>}<span className={`mini-dot ${p.accepted ? 'pass' : 'blocked'}`}/></button>)}</div><small>Each change needs your approval</small></div>}
            {current && <div className="approval-bar" aria-label="Change approval"><div>{current.decision === 'approved' ? <><span className="approval-icon"><Check size={18}/></span><div><strong>Approved for your deck</strong><small>This change will be included in your next export.</small></div></> : <><ShieldCheck size={20}/><div><strong>{current.accepted ? current.decision === 'rejected' ? 'Disapproved' : 'Pending your approval' : 'Approval blocked by failed checks'}</strong><small>{current.accepted ? 'Only clicking Approve change approves this suggestion. Export then creates a separate deck.' : 'Correct this draft and run the checks again before approving.'}</small></div></>}</div><div className="approval-actions"><button className="button ghost" disabled={busy} onClick={() => act(() => decide(current, current.decision === 'rejected' || current.decision === 'approved' ? 'pending' : 'rejected'))}>{current.decision !== 'pending' ? 'Clear decision' : 'Disapprove'}</button><button className={`button ${current.decision === 'approved' ? 'approved-button' : 'primary'}`} disabled={busy || !current.accepted || current.decision === 'approved'} onClick={() => act(() => decide(current, 'approved'))}><Check size={16}/>{current.decision === 'approved' ? 'Approved' : 'Approve change'}</button></div></div>}
            {!!current?.problems.length && <div className="findings"><CircleAlert size={17}/><div><strong>Why approval is blocked</strong><ul>{current.problems.map((p, i) => <li key={i}>{p}</li>)}</ul></div></div>}
            {current && <section className="why-change" aria-label="Why this change was suggested"><div className="why-head"><span className="why-icon"><Sparkles size={15}/></span><div><span className="eyebrow">WHY THIS CHANGE</span><strong>{currentGap ? <>Added for gap {gapNumber(currentGap.gap_id)}: {currentGap.title}</> : current.gap_title ? <>Added for gap: {current.gap_title}</> : 'Added for these student questions'}</strong></div>{currentGap && <Badge tone="warm">{labels[currentGap.gap_type]}</Badge>}</div><p>{opLabels[current.operation]} {placement(current)}, because {current.addresses_questions.length === 1 ? 'a student asked' : 'students asked'}:</p>{current.addresses_questions.length ? <ul className="why-questions">{current.addresses_questions.map(q => <li key={q}>{q}</li>)}</ul> : <p className="red-text">This change names no student question, so it cannot be traced to a gap.</p>}{currentGap && current.addresses_questions.length < currentGap.questions.length && <small>Answers {current.addresses_questions.length} of the gap's {currentGap.questions.length} questions. The others are listed on the gap above.</small>}</section>}
            <div className="comparison-grid"><section className="slide-panel"><div className="panel-label"><span>01 <strong>Original slide</strong></span><Badge>Slide {sourceSlide ? sourceSlide.id + 1 : '—'}</Badge></div>{sourceSlide ? <SlideImage src={`/api/slides/${sourceSlide.id}/image`} title={`Original slide ${sourceSlide.id + 1}`}/> : <div className="empty-state">No slide evidence for this topic.</div>}<div className="slide-panel-footer"><FileText size={14}/><span>{sourceSlide?.title || 'Source deck'}</span><span className="muted">Original</span></div></section>
              <section className={`slide-panel proposed ${current?.decision === 'approved' ? 'is-approved' : ''}`}><div className="panel-label"><span>02 <strong>{current ? opLabels[current.operation] : 'Suggested change'}</strong></span>{current && <Badge tone={current.accepted ? 'green' : 'red'}>{current.accepted ? <ShieldCheck size={12}/> : <CircleAlert size={12}/>} {current.accepted ? 'Checks passed · approval required' : 'Checks failed'}</Badge>}</div>{current ? <SlideImage src={`/api/proposals/${current.id}/image`} title={current.title} fallback={<div className="text-slide"><h3>{current.title}</h3><ul>{current.bullets.map((b, i) => <li key={i}>{b}</li>)}</ul></div>}/> : <div className="empty-state proposal-empty"><Layers3 size={28}/><h3>{selectedTopic?.eligible ? 'A clearer explanation starts here.' : 'No change needed.'}</h3><p>{selectedTopic?.eligible ? 'Generate a suggestion for this topic, then compare it with the original.' : 'Explore the report and questions below.'}</p>{!workspace.live_available && <small>Live generation needs GROQ_API_KEY in the server .env.</small>}</div>}<div className="slide-panel-footer"><span>{current ? current.operation === 'append_bullets' ? `Adds to slide ${current.after_slide_id + 1}` : `Follows slide ${current.after_slide_id + 1}` : 'Waiting for a suggestion'}</span>{current && <span className="muted">{current.revisions} {current.revisions === 1 ? 'revision' : 'revisions'}</span>}</div></section></div>
            <section className="evidence-panel"><div className="tabs" role="tablist">{[['questions', 'Student questions', topic.questions.length], ['report', 'Gap report'], ['source', 'Slide text'], ['content', 'Suggested text']].map(([key, label, count]) => <button role="tab" aria-selected={tab === key} className={tab === key ? 'selected' : ''} key={key} onClick={() => setTab(key)}>{label}{count != null && <span>{count}</span>}</button>)}</div><div className="tab-content" role="tabpanel">{tab === 'questions' && (gapList.length ? <><p className="section-note">Grouped by the gap each question exposed. Highlighted questions are the ones the selected change answers; usefulness still needs review.</p>{gapList.map((g, gi) => <div className="question-group" key={g.gap_id}><h4>Gap {gi + 1} · {g.title}<span>{g.questions.length}</span></h4>{questionRows(g.questions)}</div>)}{!!topic.questions_outside_gaps?.length && <div className="question-group quiet"><h4>Answered by the deck · in no gap<span>{topic.questions_outside_gaps.length}</span></h4>{questionRows(topic.questions_outside_gaps)}</div>}</> : <><p className="section-note">The questions behind this topic. Highlighted questions are the ones the selected change answers; usefulness still needs review.</p>{questionRows(topic.questions)}</>)}{tab === 'report' && <div className="prose">{topic.report.report_text}</div>}{tab === 'source' && <div className="prose">{sourceSlide?.text || 'No extractable text.'}</div>}{tab === 'content' && (current ? <div className="prose"><h3>{current.title}</h3><ul>{current.bullets.map((b, i) => <li key={i}>{b}</li>)}</ul></div> : <p className="section-note">No suggestion selected.</p>)}</div></section>
          </>}
          <footer className="workspace-footer"><span>Margin · Lecture workspace</span><span>Every explanation deserves a second look.</span></footer>
        </main>
      </div>}

      {page === 'teacher' && <TeacherReview proposals={proposals} gaps={gapsById} busy={busy} onDecide={(p, d) => act(() => decide(p, d))} onOpen={p => { pendingSelect.current = p.id; if (p.topic_id === topicId) setSelectedId(p.id); setTopicId(p.topic_id); setPage('review'); }}/>}
      {page === 'presentation' && <Presentation proposals={proposals} gaps={gapsById}/>}
      {page === 'demo' && <LiveDemo workspace={workspace} proposals={proposals} gaps={gapsById}/>}

      {page === 'evaluation' && <main className="wide-main"><div className="page-heading"><div><div className="eyebrow">MEASURE THE DIFFERENCE</div><h1>Evidence, before confidence.</h1><p>Track what passed the checks, then measure what actually helped.</p></div><button className="button secondary" onClick={() => act(async () => saveJson('editor-review.json', await api('/evaluation/template')))}><ArrowDownToLine size={15}/>Review form</button></div>
        <BeforeAfter/>
        {metrics ? <><div className="stats-grid"><Metric label="Recorded pass rate" value={percent(metrics.automatic.recorded_pass_rate)} detail={`${fraction(metrics.automatic.recorded_pass_rate)} saved proposals`}/><Metric label="Proposals revised" value={percent(metrics.automatic.revised_proposal_rate)} detail={fraction(metrics.automatic.revised_proposal_rate)}/><Metric label="Human usability" value={percent(metrics.human?.usable_rate_among_reviewed)} detail={metrics.human ? `${fraction(metrics.human.usable_rate_among_reviewed)} fully reviewed` : 'Independent review required'}/><Metric label="Coverage improvement" value={metrics.human?.coverage.improvement_percentage_points == null ? 'Not measured' : `${metrics.human.coverage.improvement_percentage_points.toFixed(1)} pp`} detail={metrics.human ? `${fraction(metrics.human.coverage.paired_review_completion)} questions reviewed` : 'Paired before/after review required'}/></div>
        <section className="surface review-instructions"><div className="section-heading"><div><h2>Make the human review count.</h2><p>Use the actual original and edited decks. Assess all proposals, including blocked ones.</p></div><ShieldCheck size={25}/></div><div className="rubric-grid">{[['01', 'Technically correct', 'Verify the explanation against trusted references.'], ['02', 'Fulfills its purpose', 'Resolves the confusion or preserves meaning in a repair.'], ['03', 'Easy to read', 'Check both the wording and rendered slide layout.'], ['04', 'A useful change', 'Adds missing explanation or repairs a broken layout.']].map(([n, title, text]) => <div key={n}><span>{n}</span><h3>{title}</h3><p>{text}</p></div>)}</div><div className="review-upload"><span><strong>{metrics.human?.reviewer ? `Reviewed by ${metrics.human.reviewer}` : 'Your independent scores belong here.'}</strong><small>Download the form, fill true/false labels, then upload it. Unreviewed fields stay null.</small></span><input ref={fileInput} type="file" accept=".json,application/json" hidden onChange={e => { const file = e.target.files?.[0]; if (file) act(async () => { if (file.size > 1_000_000) throw new Error('Review form exceeds 1 MB'); const form = JSON.parse(await file.text()); setMetrics(await api('/evaluation', { method: 'POST', body: JSON.stringify(form) })); setNotice('Human review loaded. Scores updated.'); }); e.target.value = ''; }}/><button className="button primary" onClick={() => fileInput.current.click()}>Upload completed review <ArrowRight size={15}/></button></div></section>
        {metrics.human && <section className="surface"><div className="section-heading"><h2>Review completeness & outcomes</h2></div><div className="score-table">{[['Edit review completion', metrics.human.edit_review_completion], ['Confirmed usable across all proposals', metrics.human.confirmed_usable_yield_all_proposals], ['Usable among reviewed accepted edits', metrics.human.usable_rate_among_reviewed_accepted], ['Original deck question coverage', metrics.human.coverage.before], ['Edited deck question coverage', metrics.human.coverage.after], ['Paired question review completion', metrics.human.coverage.paired_review_completion]].map(([name, m]) => <div key={name}><span>{name}</span><small>{fraction(m)}</small><strong>{percent(m)}</strong></div>)}</div></section>}
        <section className="surface"><div className="section-heading"><h2>How to read these scores</h2><button className="button ghost" onClick={() => saveJson('editor-metrics.json', metrics)}><ArrowDownToLine size={14}/>Export metrics</button></div><ul className="limitations">{metrics.limitations.map((l, i) => <li key={i}>{l}</li>)}</ul><p className="section-note">Human review uploads are evaluated in this browser session. Keep the downloaded JSON as your review record.</p></section></> : <div className="empty-state"><Loader2 className="spin"/>Loading evaluations…</div>}
      </main>}

      {page === 'layouts' && <main className="wide-main"><div className="page-heading"><div><div className="eyebrow">RESTORE THE READING EXPERIENCE</div><h1>Let the content breathe.</h1><p>Find overlapping text and obscured content. Confirm a slide before requesting a repair.</p></div><button className="button primary" disabled={busy} onClick={() => act(async () => setIssues(await api('/layout-issues')))}>{busy ? <Loader2 size={15} className="spin"/> : <Search size={15}/>}Scan layouts</button></div>{issues == null ? <div className="surface empty-state"><LayoutDashboard size={32}/><h2>A closer look at the deck.</h2><p>Run a layout scan to find slides worth checking. It uses the source deck and no model calls.</p></div> : <div className="layout-grid">{issues.map(issue => { const repairs = proposals.filter(p => p.operation === 'repair_slide' && p.after_slide_id === issue.slide_id); const running = runs.some(r => r.kind === 'repair' && r.target_id === issue.slide_id && ['running', 'queued'].includes(r.status)); return <section className="surface layout-card" key={issue.slide_id}><div className="section-heading"><h2>Slide {issue.slide_id + 1}</h2><Badge>Needs a look</Badge></div><SlideImage src={`/api/slides/${issue.slide_id}/image`} title={`Slide ${issue.slide_id + 1}`}/><ul className="layout-reasons">{issue.reasons.map((r, i) => <li key={i}>{r}</li>)}</ul><button className="button secondary" disabled={busy || !workspace.live_available || running} onClick={() => act(() => startRun('repair', issue.slide_id))}>{running ? <Loader2 size={14} className="spin"/> : <Play size={14}/>}Confirm & plan repair</button>{repairs.map(p => <div className="repair-result" key={p.id}><strong>{p.title}</strong><Badge tone={p.accepted ? 'green' : 'red'}>{p.accepted ? 'Checks passed · approval required' : 'Checks failed'}</Badge><SlideImage src={`/api/proposals/${p.id}/image`} title={`Repair of slide ${issue.slide_id + 1}`}/><ul>{p.bullets.map((b, i) => <li key={i}>{b}</li>)}</ul>{!!p.problems.length && <p className="red-text">{p.problems.join('; ')}</p>}<button className="button primary" disabled={busy || !p.accepted} onClick={() => act(() => decide(p, p.decision === 'approved' ? 'pending' : 'approved'))}><Check size={14}/>{p.decision === 'approved' ? 'Clear approval' : 'Approve repair'}</button></div>)}</section>; })}{!issues.length && <div className="empty-state">No candidate layout issues found.</div>}</div>}</main>}

      {page === 'activity' && <main className="wide-main"><div className="page-heading"><div><div className="eyebrow">A RECORD OF THE WORK</div><h1>Nothing behind the curtain.</h1><p>Follow each run, inspect its checks, and stop work when you need to.</p></div><Badge><span className="online-dot"/>{runs.filter(r => r.status === 'running').length} running</Badge></div><div className="surface"><div className="section-heading"><h2>Run history</h2><span className="muted">Stored locally</span></div>{runs.length ? runs.map(run => <div className="run-row" key={run.id}><div className={`run-status-icon ${run.status}`}>{run.status === 'running' ? <Loader2 className="spin" size={17}/> : run.status === 'completed' ? <Check size={17}/> : run.status === 'failed' ? <CircleAlert size={17}/> : <Clock3 size={17}/>}</div><div className="run-copy"><strong>{run.kind === 'gap' ? `Topic ${run.target_id + 1} · ${run.gap_id ? `Gap ${run.gap_id}` : 'New explanations'}` : run.kind === 'repair' ? `Slide ${run.target_id + 1} · Layout repair` : 'Export approved changes'}</strong><span>{run.message}</span><small>{new Date(run.created_at * 1000).toLocaleString()} · {run.id.slice(0, 8)}</small></div><Badge tone={run.status === 'completed' ? 'green' : run.status === 'failed' ? 'red' : ''}>{run.status}</Badge><button className="button ghost" onClick={() => act(async () => setActiveRun(await api(`/runs/${run.id}`)))}>Details <ChevronRight size={14}/></button>{['running', 'queued'].includes(run.status) && <IconButton title="Cancel run" disabled={busy} onClick={() => act(async () => { const data = await api(`/runs/${run.id}/cancel`, { method: 'POST' }); setNotice(data.message); })}><Square size={15}/></IconButton>}</div>) : <div className="empty-state"><Clock3 size={30}/><h3>A clean slate.</h3><p>Your live generation and export runs will appear here.</p></div>}</div>
        <details className="surface policy-details"><summary>Execution limits & memory policy <ChevronDown size={16}/></summary><div className="policy-grid">{[['Provider', 'Groq'], ['Concurrent live runs', '1'], ['Queued / active tasks', '4 maximum'], ['Model calls per run', workspace.policy.max_calls], ['Run deadline', `${workspace.policy.deadline_seconds}s`], ['Request timeout', `${workspace.policy.request_timeout_seconds}s`], ['Prompt + output estimate', `${workspace.policy.max_request_tokens.toLocaleString()} tokens maximum`], ['Retries per call', workspace.policy.max_attempts - 1], ['Evidence memory', 'Relevant source excerpts, rebuilt per task'], ['Durable memory', 'Local SQLite checkpoints and approvals'], ['Preview cache', '12 MB · 12 items · 5 minute TTL'], ['History', '100 recent runs · 150 events per run']].map(([label, value]) => <div key={label}><span>{label}</span><strong>{value}</strong></div>)}</div></details>
        {activeRun && <section className="surface"><div className="section-heading"><h2>Run {activeRun.id.slice(0, 8)}</h2><IconButton title="Close run details" onClick={() => setActiveRun(null)}><X size={17}/></IconButton></div>{activeRun.telemetry && <div className="stats-grid compact"><Metric label="Model requests" value={activeRun.telemetry.calls}/><Metric label="Elapsed" value={`${activeRun.telemetry.elapsed_seconds}s`}/><Metric label="Provider token usage" value={activeRun.telemetry.responses_with_usage ? activeRun.telemetry.actual_tokens.toLocaleString() : 'Unavailable'}/><Metric label="Estimated reservations" value={activeRun.telemetry.estimated_reserved_tokens.toLocaleString()}/></div>}<div className="event-list">{activeRun.events.map((event, i) => <div key={i}><span>{new Date(event.at * 1000).toLocaleTimeString()}</span><strong>{event.event.replaceAll('_', ' ')}</strong><code>{Object.entries(event).filter(([k]) => !['at', 'event'].includes(k)).map(([k, v]) => `${k}: ${v}`).join(' · ')}</code></div>)}</div></section>}
      </main>}
    </div>
  </div>;
}

class ErrorBoundary extends React.Component {
  state = { error: false };
  static getDerivedStateFromError() { return { error: true }; }
  render() { return this.state.error ? <main className="boot"><h1>The workspace needs a refresh.</h1><p>Your saved approvals are retained.</p><button className="button primary" onClick={() => location.reload()}>Reload workspace</button></main> : this.props.children; }
}
createRoot(document.getElementById('root')).render(<ErrorBoundary><App/></ErrorBoundary>);
