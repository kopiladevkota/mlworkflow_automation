// The seven tabs of the lab.
import { useEffect, useMemo, useState, type ReactNode } from 'react'
import { Counterfactual, Code, DecisionList, Dependence, FairnessTable } from './blocks'
import { Bars, Beeswarm, Heatmap, Histogram, Lines, Scatter, Table, Waterfall, type Series } from './charts'
import { engine } from './engine'
import { compact, num, pct, plural } from './format'
import type { Demo, Json, Overview, Report, RowExplanation } from './types'

export interface PanelProps { overview: Overview; report: Report; demo: Demo | null; live: boolean; onAsk: (text: string) => void; goLive: () => void }

export function Card({ title, note, children, wide, id }: { title: string; note?: ReactNode; children: ReactNode; wide?: boolean; id?: string }) {
  return <section className={`card ${wide ? 'wide' : ''}`} id={id}><h3>{title}</h3>{note && <p className="note">{note}</p>}{children}</section>
}

export function NeedsEngine({ what, goLive }: { what: string; goLive: () => void }) {
  return <p className="needs">This is a recorded run. <button className="link" onClick={goLive}>Start the live engine</button> to {what}.</p>
}

/** Runs an engine call and keeps its result, its error and whether it is busy. */
function useCall<T>() {
  const [state, setState] = useState<{ value: T | null; error: string; busy: boolean }>({ value: null, error: '', busy: false })
  const run = async (work: () => Promise<T>) => {
    setState(s => ({ ...s, busy: true, error: '' }))
    try { setState({ value: await work(), error: '', busy: false }) } catch (e) { setState(s => ({ ...s, error: (e as Error).message, busy: false })) }
  }
  return { ...state, run, set: (value: T | null) => setState({ value, error: '', busy: false }) }
}

// ---- Data ----

export function DataPanel({ overview, onAsk }: { overview: Overview; onAsk: (t: string) => void }) {
  const { load, profile, preview } = overview
  return (
    <div className="grid">
      <Card title={`${load.name}: ${plural(profile.rows_total, 'row')}, ${plural(profile.n_columns, 'column')}`} id="t-quality"
        note={load.sampled ? `A random sample of ${load.rows_used.toLocaleString('en')} rows is used.` : undefined}>
        <div className="score"><b>{profile.quality_score}</b><span>out of 100 for data quality</span><progress max={100} value={profile.quality_score} /></div>
        {profile.issues.length ? <ul className="plain">{profile.issues.slice(0, 7).map(i => <li key={i.title}><b>{i.title}.</b> {i.detail}</li>)}</ul> : <p>No problems found.</p>}
      </Card>
      <Card title="How strongly columns relate" note="One 0 to 1 scale for numbers and categories alike. Association is not cause."><Heatmap {...profile.association} /></Card>
      <Card title="Columns" wide>
        <div className="columns">
          {profile.columns.slice(0, 40).map(c => (
            <button className={`column ${c.name === overview.target ? 'target' : ''}`} key={c.name} onClick={() => onAsk(`Describe ${c.name}`)}>
              <span><b>{c.name}</b><small>{c.name === overview.target ? 'to predict' : c.role.replace('number_text', 'numbers as text')}{c.missing > 0 && `, ${pct(c.missing_rate, 1)} missing`}</small></span>
              {c.histogram ? <Histogram {...c.histogram} name={c.name} /> : c.top ? <span className="stack" title={c.top.map(t => `${t.value}: ${t.count}`).join('\n')}>{c.top.slice(0, 6).map((t, i) => <i key={t.value} style={{ flexGrow: t.count, opacity: 1 - i * 0.14 }}>{t.count / profile.rows > 0.22 ? t.value : ''}</i>)}</span> : <span className="examples">{c.examples.join(', ')}</span>}
            </button>
          ))}
        </div>
      </Card>
      <Card title="First rows" wide><Table stick columns={preview.columns} rows={preview.rows.slice(0, 8).map(r => r.map(v => (v === null ? <span className="gap">missing</span> : num(v))))} /></Card>
    </div>
  )
}

// ---- Decisions ----

const STAGES: [string, string][] = [['clean', 'Cleaning'], ['plan', 'Planning'], ['trust', 'Checks that need you'], ['features', 'Features'], ['models', 'Models']]

export function DecisionsPanel({ report, onAsk }: PanelProps) {
  const blocked = report.decisions.filter(d => d.level === 'critical')
  return (
    <div className="grid">
      {blocked.length > 0 && <Card title="Stopped before it could mislead you" wide id="t-leak"><DecisionList items={blocked} onAsk={onAsk} /></Card>}
      {STAGES.map(([key, title]) => {
        const items = report.decisions.filter(d => d.stage === key && d.level !== 'critical')
        return items.length ? <Card key={key} title={title} id={`t-${key}`}><DecisionList items={items} onAsk={onAsk} /></Card> : null
      })}
      <Card title="What to do next"><ul className="plain">{report.next_steps.map(s => <li key={s}>{s}</li>)}</ul></Card>
    </div>
  )
}

// ---- Models ----

export function ModelsPanel({ report }: PanelProps) {
  const metric = report.evaluation.metric
  const rounds = report.race.length ? report.race[0].rounds : 0
  return (
    <div className="grid">
      <Card title={`Winner: ${report.model.label}`} note={`Cross-validated ${metric} ${num(report.model.cv)}, give or take ${num(report.model.cv_std)} between folds.`}>
        {report.model.members.map((m: Json) => (
          <details key={m.key} open={report.model.members.length === 1}><summary>{m.label}{report.model.members.length > 1 && `, weight ${m.weight}`}</summary>
            <dl className="params">{Object.entries(m.params).filter(([k]) => !['n_jobs', 'random_state', 'verbose', 'deterministic', 'force_row_wise'].includes(k)).map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{num(v)}</dd></div>)}</dl></details>
        ))}
      </Card>
      <Card title="Every family that was tried" note="Cross-validated on training rows only. Families that fell behind on few rows were dropped early to save time." id="t-race">
        <Bars items={report.leaderboard.map(m => ({ label: m.label, value: Math.max(m.score, report.task === 'regression' ? -1 : 0), note: m.stopped_at ? `stopped at ${m.stopped_at.toLocaleString('en')} rows` : m.tuned ? 'tuned' : '' }))} />
      </Card>
      {report.tuning.map(t => (
        <Card key={t.model} title={`Tuning ${t.label}`} note={`${t.history.length - 1} settings, chosen by ${report.tuner}. Weak ones were abandoned after two folds.`}>
          <Lines label={`Best score while tuning ${t.label}`} height={190} xLabel="Setting tried" xFormat={v => v.toFixed(0)} format={v => num(v)} series={[
            { name: 'Best so far', step: true, points: t.history.map((h: Json) => ({ x: h.trial, y: h.best })) },
            { name: 'This setting', dots: true, quiet: true, points: t.history.map((h: Json) => ({ x: h.trial, y: h.score })) }]} />
        </Card>
      ))}
      {report.runs?.length > 1 && <Card title="Your runs" wide note="Comparing many runs on one test set flatters the best of them, so use this list to learn, not to pick.">
        <Table columns={['Run', 'Predicts', 'Model', 'Inputs', metric, '95% interval']} rows={report.runs.map(r => [r.run, r.target, r.model, r.inputs, num(r.score), `${num(r.low)} to ${num(r.high)}`])} /></Card>}
      {rounds > 1 && <Card title="How the race narrowed" wide><Table columns={['Family', ...Array.from({ length: rounds }, (_, i) => `${report.race.find(r => r.round === i + 1).rows.toLocaleString('en')} rows`)]}
        rows={[...new Set(report.race.map(r => r.label))].map(name => [name, ...Array.from({ length: rounds }, (_, i) => { const r = report.race.find(x => x.label === name && x.round === i + 1); return r ? num(r.score) : 'dropped' })])} /></Card>}
    </div>
  )
}

// ---- Results ----

function ThresholdLab({ report }: { report: Report }) {
  const e = report.evaluation
  const [threshold, setThreshold] = useState<number>(Math.round(e.threshold * 100) / 100)
  const [miss, setMiss] = useState(5)
  const [alarm, setAlarm] = useState(1)
  const at = e.thresholds.find((r: Json) => Math.abs(r.t - threshold) < 0.005) ?? e.thresholds[49]
  const cost = (r: Json) => r.fn * miss + r.fp * alarm
  const best = e.thresholds.reduce((a: Json, b: Json) => (cost(b) < cost(a) ? b : a))
  const [no, yes] = report.classes!
  return (
    <div className="threshold">
      <label>Answer “{yes}” from {pct(threshold)} upward<input type="range" min={0.01} max={0.99} step={0.01} value={threshold} onChange={x => setThreshold(+x.target.value)} /></label>
      <div className="confusion" role="table" aria-label="Test rows by real and predicted outcome">
        <span /><b>Said {no}</b><b>Said {yes}</b>
        <b>Really {no}</b><i className="right">{at.tn}</i><i className="wrong">{at.fp}<small>false alarms</small></i>
        <b>Really {yes}</b><i className="wrong">{at.fn}<small>missed</small></i><i className="right">{at.tp}</i>
      </div>
      <p>Precision {pct(at.tp / Math.max(1, at.tp + at.fp))}, recall {pct(at.tp / Math.max(1, at.tp + at.fn))}. What does each mistake cost you?</p>
      <div className="costs">
        <label>One missed “{yes}”<input type="number" min={0} value={miss} onChange={x => setMiss(Math.max(0, +x.target.value))} /></label>
        <label>One false alarm<input type="number" min={0} value={alarm} onChange={x => setAlarm(Math.max(0, +x.target.value))} /></label>
      </div>
      <Lines label="Total cost for each threshold" height={170} xLabel="Threshold" yLabel="Total cost" xFormat={v => pct(v)} mark={{ x: best.t, text: `Cheapest: ${pct(best.t)}` }} series={[{ name: 'Total cost on test rows', points: e.thresholds.map((r: Json) => ({ x: r.t, y: cost(r) })) }]} />
      <button className="chip" onClick={() => setThreshold(best.t)}>Use the cheapest threshold</button>
    </div>
  )
}

export function Verdict({ report }: { report: Report }) {
  return <div className={`verdict ${report.verdict.level}`} id="t-verdict"><h2>{report.verdict.title}</h2><p>{report.verdict.text}</p></div>
}

export function ResultsPanel({ report }: PanelProps) {
  const e = report.evaluation
  return (
    <>
      <Verdict report={report} />
      <div className="grid">
        <Card title="Against a baseline" note={`${e.rows.toLocaleString('en')} test rows, scored once. The baseline is ${e.baseline.name.toLowerCase()}.`}>
          <Table columns={['Measure', 'Model', 'Baseline']} rows={Object.entries(e.metrics).map(([k, v]) => [k, <b>{num(v)}</b>, k in e.baseline ? num(e.baseline[k]) : ''])} />
        </Card>
        {report.task === 'binary' && <Card title="Choose where to draw the line" id="t-threshold"><ThresholdLab report={report} /></Card>}
        {report.task === 'binary' && <Card title="Can the probabilities be believed?" note={`When the model says 70%, does it happen 70% of the time? On average it is off by ${num(100 * e.calibration.error, 1)} points.`}>
          <Lines label="Predicted against real frequency" x={[0, 1]} y={[0, 1]} height={260} xLabel="Predicted chance" xFormat={v => pct(v)} format={v => pct(v)} diagonal="perfect agreement" series={[{ name: 'Real share', dots: true, points: e.calibration.points.map((p: Json) => ({ x: p.predicted, y: p.actual })) }]} /></Card>}
        {report.task === 'binary' && <Card title="Ranking quality" note={`${e.metric} ${num(e.score)}: pick one “${report.positive}” and one other row at random, and this is the chance that the model ranks them the right way round.`}>
          <Lines label="ROC curve" x={[0, 1]} y={[0, 1]} height={260} xLabel="False alarm rate" xFormat={v => pct(v)} format={v => pct(v)} diagonal="guessing" series={[{ name: 'Found', points: e.roc.x.map((x: number, i: number) => ({ x, y: e.roc.y[i] })) }]} /></Card>}
        {report.task === 'regression' && <Card title="Predicted against real" note="A perfect model would put every dot on the dashed line."><Scatter label="Predicted against real values" diagonal xLabel={`Real ${report.target}`} yLabel="Predicted" points={e.scatter.actual.map((x: number, i: number) => ({ x, y: e.scatter.predicted[i] }))} /></Card>}
        {report.task === 'multiclass' && <Card title="What gets mixed up" note="Rows are the real outcome, columns are the answer given."><Table columns={['', ...report.classes!]} rows={e.confusion.map((r: number[], i: number) => [<b>{report.classes![i]}</b>, ...r.map((v, j) => <span className={i === j ? 'cell right' : v ? 'cell wrong' : 'cell'}>{v}</span>)])} /></Card>}
      </div>
    </>
  )
}

// ---- Explain ----

export function ExplainPanel({ report, demo, live }: PanelProps) {
  const [column, setColumn] = useState(0)
  const [names, setNames] = useState<Record<string, number>>({})
  const [rowName, setRowName] = useState('')
  const [row, setRow] = useState(0)
  const explained = useCall<RowExplanation>()
  const flip = useCall<Json>()
  const demoKeys = useMemo(() => Object.keys(demo?.rows ?? {}), [demo])
  useEffect(() => {
    if (live) {
      engine.call('rows').then(r => { setNames(r); show(Object.values(r)[0] as number, Object.keys(r)[0]) }).catch(() => undefined)
    } else if (demoKeys.length) { setNames({}); setRowName(demoKeys[0]); explained.set(demo!.rows[demoKeys[0]]); flip.set(demo!.flips?.[demoKeys[0]] ?? null) }
  }, [report, live]) // eslint-disable-line react-hooks/exhaustive-deps
  const show = (n: number, name = '') => {
    setRow(n); setRowName(name)
    explained.run(() => engine.call('explain', { row: n }))
    if (report.task === 'binary') flip.run(() => engine.call('flip', { row: n }))
  }
  const x = explained.value
  const percent = report.task !== 'regression'
  return (
    <div className="grid">
      <Card title="What the model leans on" note={`How much of the test score is lost when a column is shuffled.`} id="t-importance"><Bars items={report.importance.slice(0, 12).map(i => ({ label: i.column, value: i.importance, error: i.std }))} /></Card>
      <Card title={`Push and pull${report.shap.focus ? ` towards “${report.shap.focus}”` : ''}`} note="Shapley values. Each dot is one test row."><Beeswarm data={report.shap.columns} focus={report.shap.focus} /></Card>
      <Card title="Explain one prediction" id="t-row" note="From the average prediction to this one, a column at a time. The steps add up exactly.">
        <div className="chips">
          {live ? Object.entries(names).map(([name, n]) => <button key={name} className={`chip ${rowName === name ? 'on' : ''}`} onClick={() => show(n, name)}>{name}</button>)
            : demoKeys.map(k => <button key={k} className={`chip ${rowName === k ? 'on' : ''}`} onClick={() => { setRowName(k); explained.set(demo!.rows[k]); flip.set(demo!.flips?.[k] ?? null) }}>{k}</button>)}
          {live && <label className="inline">Test row<input type="number" min={0} max={report.rows.test - 1} value={row} onChange={e => show(Math.min(report.rows.test - 1, Math.max(0, +e.target.value)))} /></label>}
        </div>
        {explained.error && <p className="error">{explained.error}</p>}
        {x && <div aria-busy={explained.busy}><p>The model says <b>{num(x.prediction.prediction, 1)}</b>{x.focus && ` (${pct(x.value, 1)} chance of ${x.focus})`}. The real outcome was <b>{num(x.actual, 1)}</b>.</p><Waterfall base={x.base} value={x.value} parts={x.parts} percent={percent} /></div>}
      </Card>
      {report.task === 'binary' && <Card title="What would change the answer?" note="The smallest change found that flips this row. It describes the model, not the real world." id="t-flip">
        {flip.busy ? <p>Searching…</p> : flip.error ? <p className="error">{flip.error}</p> : flip.value && <Counterfactual c={flip.value} />}</Card>}
      <Card title="One column at a time" note="The average prediction as this column moves. The band holds the middle 80% of rows.">
        <div className="chips">{report.dependence.map((d, i) => <button key={d.column} className={`chip ${i === column ? 'on' : ''}`} onClick={() => setColumn(i)}>{d.column}</button>)}</div>
        <Dependence d={report.dependence[Math.min(column, report.dependence.length - 1)]} percent={percent} />
      </Card>
    </div>
  )
}

// ---- Predict ----

function save(text: string, name: string) {
  const link = document.createElement('a')
  link.href = URL.createObjectURL(new Blob([text], { type: 'text/csv' }))
  link.download = name
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 10000)
}

export function PredictPanel({ report, demo, live, goLive }: PanelProps) {
  const found = useCall<Json>()
  useEffect(() => { found.set(live ? null : demo?.predicted ?? null) }, [report, live]) // eslint-disable-line react-hooks/exhaustive-deps
  const upload = async (file?: File) => { if (file) found.run(async () => engine.call('predict_file', { name: file.name }, { file: await file.arrayBuffer() })) }
  const p = found.value
  const c = p?.check
  return (
    <div className="grid">
      <Card title="Predict a file of new rows" wide id="t-predict" note={`Load rows the model has never seen, with the same columns as the training table. They do not need ${report.target}. You get the same file back with the predictions added.`}>
        <div className="predict">
          {live ? <div className="actions-row"><label className="file">Choose a file of new rows<input id="new-rows" type="file" accept=".csv,.tsv,.txt" onChange={e => { upload(e.target.files?.[0]); e.target.value = '' }} /></label>
            <button className="chip" onClick={() => engine.call('example').then(text => save(text, 'example_new_rows.csv'))}>Download an example file</button></div> : <NeedsEngine what="predict your own file" goLive={goLive} />}
          {found.busy && <p>Predicting…</p>}{found.error && <p className="error">{found.error}</p>}
          {p && <>
            <p><b>{p.name}</b>: {plural(p.rows, 'row')} predicted. {p.task === 'regression' ? `Predictions run from ${compact(p.summary.min)} to ${compact(p.summary.max)}, with an average of ${compact(p.summary.mean)}.` : `${Object.entries(p.summary).map(([k, v]) => `${k}: ${(v as number).toLocaleString('en')}`).join(', ')}. ${plural(p.unsure, 'row')} should be checked by a person.`}</p>
            {p.notes.map((n: string) => <p className="needs" key={n}>{n}</p>)}
            {c && <div><p className="figure">{c.accuracy !== undefined ? <><b>{pct(c.accuracy, 1)}</b> of predictions were right</> : <><b>{compact(c.average_error)}</b> average error</>}</p>
              <p>This file also holds the real {report.target}, so the predictions could be checked on {plural(c.rows, 'row')}. The model never saw those answers. {c.accuracy !== undefined ? `Always giving the most common answer would be right ${pct(c.guessing, 1)} of the time. Averaged over the outcomes, the model finds ${pct(c.balanced, 1)} of each.` : `Always guessing the average would be off by ${compact(c.guessing_error)}. ${pct(c.in_range)} of real values fell inside the predicted range.`}</p></div>}
            <Table stick columns={p.preview.columns} rows={p.preview.rows.map((r: Json[]) => r.map((v, i) => (v === null ? <span className="gap">missing</span> : i === 0 ? <b>{num(v)}</b> : typeof v === 'boolean' ? (v ? 'yes' : 'no') : num(v))))} />
            {live && <button className="primary" onClick={() => save(p.csv, `${p.name.replace(/\.\w+$/, '')}_predictions.csv`)}>Download all predictions</button>}
          </>}
        </div>
      </Card>
      <Card title="Predict one case" wide note="Change any value and see the prediction."><WhatIf report={report} live={live} goLive={goLive} /></Card>
    </div>
  )
}

function WhatIf({ report, live, goLive }: { report: Report; live: boolean; goLive: () => void }) {
  const first = () => Object.fromEntries(report.form.map(f => [f.name, f.value === null ? '' : String(f.value)]))
  const [record, setRecord] = useState<Record<string, string>>(first)
  const [all, setAll] = useState(false)
  const answer = useCall<Json>()
  useEffect(() => { setRecord(first()); answer.set(null) }, [report]) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (!live) return
    const wait = setTimeout(() => answer.run(async () => { const r = await engine.call('predict', { record }); return { ...r.predictions[0], level: r.level } }), 250)
    return () => clearTimeout(wait)
  }, [record, live]) // eslint-disable-line react-hooks/exhaustive-deps
  if (!live) return <NeedsEngine what="make new predictions" goLive={goLive} />
  const p = answer.value
  return (
    <>
      <div className="form">
        {report.form.slice(0, all ? undefined : 8).map(f => (
          <label key={f.name}>{f.name}
            {f.kind === 'choice' ? <select value={record[f.name] ?? ''} onChange={e => setRecord({ ...record, [f.name]: e.target.value })}><option value="">missing</option>{f.options.map((o: string) => <option key={o}>{o}</option>)}</select>
              : <input type={f.kind === 'number' ? 'number' : 'text'} step="any" value={record[f.name] ?? ''} onChange={e => setRecord({ ...record, [f.name]: e.target.value })} />}
          </label>
        ))}
      </div>
      {report.form.length > 8 && <button className="link" onClick={() => setAll(!all)}>{all ? 'Show fewer columns' : `Show all ${report.form.length} columns`}</button>}
      {answer.error && <p className="error">{answer.error}</p>}
      {p && <div className="answer" aria-live="polite"><b>{num(p.prediction, 1)}</b>{p.probabilities ? <Bars format="percent" max={1} items={Object.entries(p.probabilities).map(([label, value]) => ({ label, value: value as number }))} /> : <span>Between {compact(p.low)} and {compact(p.high)}, with {pct(p.level)} confidence.</span>}
        {p.plausible && p.plausible.length !== 1 && <p>{p.plausible.length ? `At ${pct(p.level)} confidence it cannot rule out ${p.plausible.join(' or ')}.` : 'This row looks unlike the training data, so do not rely on the answer.'}</p>}</div>}
    </>
  )
}

// ---- Trust ----

export function TrustPanel({ overview, report, demo, live, goLive }: PanelProps) {
  const c = report.conformal
  const metric = report.evaluation.metric
  const options = live ? overview.profile.columns.filter(x => ['categorical', 'boolean', 'numeric'].includes(x.role) && x.name !== report.target).map(x => x.name) : Object.keys(demo?.fairness ?? {})
  const [group, setGroup] = useState('')
  const fair = useCall<Json>()
  const drift = useCall<Json>()
  const pick = (name: string) => { setGroup(name); if (live) fair.run(() => engine.call('fairness', { column: name })); else fair.set(demo!.fairness[name]) }
  useEffect(() => { drift.set(null); if (options.length) pick(options.find(o => /sex|gender|age|marital/i.test(o)) ?? options[0]) }, [report, live]) // eslint-disable-line react-hooks/exhaustive-deps
  const f = fair.value
  const upload = async (file?: File) => { if (file) drift.run(async () => engine.call('drift', { name: file.name }, { file: await file.arrayBuffer() })) }
  return (
    <div className="grid">
      <Card title="Does it know when it does not know?" id="t-conformal" note={`Answers are calibrated to contain the truth ${pct(c.level)} of the time (conformal prediction).`}>
        <p className="figure"><b>{pct(c.coverage, 1)}</b> covered on {c.test_rows.toLocaleString('en')} unseen rows</p>
        {report.task === 'regression' ? <p>Every prediction comes with a range of ± {compact(c.quantile)}.</p> : <Bars format="percent" max={1} items={[{ label: 'One clear answer', value: c.certain }, { label: 'Needs a person', value: c.unsure }, { label: 'Unlike anything seen', value: c.none }]} />}
      </Card>
      <Card title="Would more data help?" note="The same model, trained on growing shares of the training rows."><Lines label="Learning curve" height={220} xLabel="Training rows" format={v => num(v)} series={[{ name: metric, dots: true, points: report.learning_curve.map(p => ({ x: p.rows, y: p.score })) }]} /></Card>
      <Card title="Is it fair across groups?" id="t-fairness">
        <label className="inline">Compare by<select value={group} onChange={e => pick(e.target.value)}>{options.map(o => <option key={o}>{o}</option>)}</select></label>
        {fair.error && <p className="error">{fair.error}</p>}
        {f && <div aria-busy={fair.busy}><FairnessTable f={f} />
          {f.impact_ratio != null && <p>The lowest selection rate is <b>{num(f.impact_ratio, 2)}</b> times the highest. {f.flag ? 'Below 0.8 is a common prompt to investigate. Compare the real rates before calling it bias.' : 'That is within the common 0.8 guideline.'}</p>}
          {f.gap != null && <p>The gap between groups is {num(f.gap)}. {f.flag ? 'That is large enough to investigate.' : 'That is small.'}</p>}</div>}
      </Card>
      <Card title="What if values go missing?" note="The test score as more and more cells are erased at random."><Lines label="Score as cells go missing" height={220} xLabel="Cells erased" xFormat={v => pct(v)} format={v => num(v)} series={[{ name: metric, dots: true, points: report.stress.map(p => ({ x: p.missing, y: p.score })) }]} /></Card>
      <Card title="Has the world changed?" wide note="Load newer data with the same columns. Each one is compared with the training rows (population stability index).">
        {live ? <label className="file">Choose a newer file<input type="file" accept=".csv,.tsv,.txt" onChange={e => upload(e.target.files?.[0])} /></label> : <NeedsEngine what="check your own newer data" goLive={goLive} />}
        {drift.busy && <p>Comparing…</p>}{drift.error && <p className="error">{drift.error}</p>}
        {drift.value && <><p>{drift.value.drifted ? `${plural(drift.value.drifted, 'column')} changed a lot.` : 'No column changed much.'} The average prediction went from {num(drift.value.prediction_before)} to {num(drift.value.prediction_now)}.</p>
          <Table columns={['Column', 'Change', 'Index', 'New values']} rows={drift.value.columns.slice(0, 12).map((d: Json) => [d.column, d.level, num(d.psi), (d.new_values ?? []).join(', ')])} /></>}
      </Card>
    </div>
  )
}

// ---- Export ----

export function ExportPanel({ report, demo, live, goLive }: PanelProps) {
  const [script, setScript] = useState(demo?.script ?? '')
  const [copied, setCopied] = useState(false)
  const check = useCall<Json>()
  const zip = useCall<boolean>()
  useEffect(() => { if (live) engine.call('script').then(setScript).catch(() => undefined); else setScript(demo?.script ?? ''); check.set(live ? null : demo?.verify) }, [report, live]) // eslint-disable-line react-hooks/exhaustive-deps
  const download = () => zip.run(async () => {
    const link = document.createElement('a')
    link.href = URL.createObjectURL(new Blob([await engine.call('export')], { type: 'application/zip' }))
    link.download = `${report.target}-model.zip`
    link.click()
    setTimeout(() => URL.revokeObjectURL(link.href), 10000)
    return true
  })
  const v = check.value
  return (
    <div className="grid">
      <Card title="Take it with you" id="t-export" note="Nothing here depends on this website.">
        <ul className="plain"><li><b>train.py</b> rebuilds the model from your file and prints its score</li><li><b>notebook.ipynb</b> has the same steps, each with its reason</li><li><b>service/</b> is a prediction API with a Dockerfile</li><li><b>MODEL_CARD.md</b> lists results, limits and every decision</li><li><b>report.json</b> holds every number behind the charts</li></ul>
        {live ? <button className="primary" disabled={zip.busy} onClick={download}>{zip.busy ? 'Packing…' : 'Download the zip'}</button> : <NeedsEngine what="download the full zip" goLive={goLive} />}
        {zip.error && <p className="error">{zip.error}</p>}
      </Card>
      <Card title="Does the exported code really work?" note="This runs train.py from scratch on the original file and compares the two scores." id="t-verify">
        {live && <button className="primary" disabled={check.busy} onClick={() => check.run(() => engine.call('verify'))}>{check.busy ? 'Running train.py…' : 'Run the exported code'}</button>}
        {check.error && <p className="error">{check.error}</p>}
        {v && <><Table columns={['', 'Test score']} rows={[['Reported here', num(v.reported, 6)], ['From train.py', num(v.rerun, 6)]]} /><p className={v.match ? 'ok' : 'error'}>{v.match ? 'They match.' : 'They differ, so do not rely on the export.'}</p></>}
      </Card>
      <Card title="train.py" wide note="The cleaning, features and model below are the code that ran, not a description of it.">
        <button className="chip" onClick={() => navigator.clipboard.writeText(script).then(() => { setCopied(true); setTimeout(() => setCopied(false), 1500) }).catch(() => undefined)}>{copied ? 'Copied' : 'Copy train.py'}</button>
        <Code text={script || 'Loading…'} />
      </Card>
    </div>
  )
}

/** What people see while a model is being trained. */
export function Progress({ stage, race, tune, decisions, onStop }: { stage: string; race: Json[]; tune: Json[]; decisions: Json[]; onStop: () => void }) {
  const latest = new Map<string, Json>()
  race.forEach(r => latest.set(r.model, r))
  const byModel = new Map<string, Json[]>()
  tune.forEach(t => byModel.set(t.label, [...(byModel.get(t.label) ?? []), t]))
  const series: Series[] = [...byModel].map(([name, h]) => ({ name, step: true, points: h.map(t => ({ x: t.trial, y: t.best })) }))
  return (
    <div className="grid" aria-live="polite">
      <Card title={`${stage}…`} wide note="Python is working in this tab. You can keep reading."><progress /><button className="link" onClick={onStop}>Stop</button></Card>
      <Card title="The race so far">{latest.size ? <Bars items={[...latest.values()].sort((a, b) => b.score - a.score).map(r => ({ label: r.label, value: Math.max(0, r.score), note: `${r.rows.toLocaleString('en')} rows` }))} /> : <p>Waiting for the first model…</p>}
        {series.some(s => s.points.length > 1) && <Lines label="Best score while tuning" height={170} xLabel="Setting tried" xFormat={v => v.toFixed(0)} format={v => num(v)} series={series} />}</Card>
      <Card title="Decisions so far"><DecisionList items={decisions as never} /></Card>
    </div>
  )
}
