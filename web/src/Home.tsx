import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import benchmark from './benchmark.json'
import { num, pct } from './format'
import type { Json } from './types'

interface Passenger { p: number; y: number; age: number | null; sex: string; pclass: number }

export function Home({ open, tour, pickFile }: { open: (key: string) => void; tour: () => void; pickFile: (f: File) => void }) {
  return (
    <main>
      <Hero open={open} tour={tour} pickFile={pickFile} />
      <Steps />
      <Stories open={open} />
      <Benchmark />
      <Architecture />
      <Rebuilt />
    </main>
  )
}

/** Every held-out Titanic passenger, placed by predicted chance of survival. The line is the decision threshold. */
function Hero({ open, tour, pickFile }: { open: (key: string) => void; tour: () => void; pickFile: (f: File) => void }) {
  const [data, setData] = useState<{ threshold: number; score: number; rows: Passenger[] } | null>(null)
  const [line, setLine] = useState(0.5)
  const box = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(1000)
  useEffect(() => { fetch(new URL('demos/hero.json', document.baseURI)).then(r => r.json()).then(d => { setData(d); setLine(Math.round(100 * d.threshold) / 100) }).catch(() => undefined) }, [])
  useLayoutEffect(() => {
    const watch = new ResizeObserver(() => setWidth(box.current?.clientWidth ?? 1000))
    if (box.current) watch.observe(box.current)
    return () => watch.disconnect()
  }, [])
  const size = width < 560 ? 9 : 15
  const field = useMemo(() => {
    const columns = Math.max(12, Math.floor(width / (size + 3)))
    const used = new Array(columns).fill(0)
    const dots = [...(data?.rows ?? [])].sort((a, b) => a.p - b.p).map(r => { const c = Math.min(columns - 1, Math.floor(r.p * columns)); return { ...r, x: (c + 0.5) * (width / columns), n: used[c]++ } })
    return { dots, tallest: Math.max(6, ...used) }
  }, [data, width, size])
  const height = field.tallest * (size + 3) + 12
  const flagged = field.dots.filter(d => d.p >= line)
  const right = flagged.filter(d => d.y).length
  const missed = field.dots.filter(d => d.y && d.p < line).length
  return (
    <section className="hero">
      <div className="wrap">
        <div className="hero-text">
          <h1>AutoML that shows its work</h1>
          <p>Load a table and talk to it. The agent cleans the data, races and tunes models, explains every decision and hands you the code. It all runs in this browser tab, so your data stays with you.</p>
          <div className="actions">
            <button className="primary" onClick={tour}>Take the two-minute tour</button>
            <button className="secondary" onClick={() => open('titanic')}>Open the lab</button>
            <label className="file light">Use my own file<input type="file" accept=".csv,.tsv,.txt" onChange={e => e.target.files?.[0] && pickFile(e.target.files[0])} /></label>
          </div>
        </div>
        <div className="field" ref={box}>
          <p className="field-title">{field.dots.length || 157} Titanic passengers the model had never seen. Drag the line.</p>
          <div className="field-plot" style={{ height }}>
            {field.dots.map((d, i) => <i key={i} className={`${d.y ? 'yes' : 'no'} ${d.p >= line ? '' : 'dim'}`} style={{ width: size, height: size, left: d.x - size / 2, bottom: d.n * (size + 3) }} title={`${d.sex}, ${d.age === null ? 'age unknown' : `age ${num(d.age, 0)}`}, class ${d.pclass}. Predicted chance: ${pct(d.p)}. ${d.y ? 'Survived' : 'Died'}.`} />)}
            <span className="line" style={{ left: `${100 * line}%` }}><b>{pct(line)}</b></span>
          </div>
          <input type="range" min={0.02} max={0.98} step={0.01} value={line} onChange={e => setLine(+e.target.value)} aria-label="Decision threshold for predicting survival" />
          <div className="field-axis"><span>Unlikely to survive</span><span>Likely to survive</span></div>
          <p className="field-read" aria-live="polite">Saying “survived” from {pct(line)} upward picks <b>{flagged.length}</b> people. <b>{right}</b> of them did survive, <b>{flagged.length - right}</b> did not, and <b>{missed}</b> survivors are missed.</p>
          <ul className="legend"><li><i className="yes" />Survived</li><li><i className="no" />Died</li></ul>
        </div>
      </div>
    </section>
  )
}

const STEPS = [
  ['Read', 'Types, gaps, copies, odd codes and columns that repeat each other. A quality score with the reason for every point lost.'],
  ['Seal', 'A fifth of the rows is set aside before anything is learned. It is opened once, at the end.'],
  ['Clean', 'Money stored as text, dates, spelling variants, long tails. Every step is written as readable pandas.'],
  ['Invent', 'Ratios and products of columns, kept only when they beat both parents and lift the whole model.'],
  ['Race', 'Seven or eight model families under cross-validation. The weak are dropped early, the best are tuned with Optuna and blended.'],
  ['Answer', 'A score with its interval, a plain verdict, explanations, fairness checks and code that reproduces the number.'],
]

function Steps() {
  return (
    <section className="band"><div className="wrap">
      <h2>What happens when you press Train</h2>
      <ol className="steps">{STEPS.map(([name, text]) => <li key={name}><h3>{name}</h3><p>{text}</p></li>)}</ol>
    </div></section>
  )
}

function Stories({ open }: { open: (key: string) => void }) {
  const stories = [
    { key: 'titanic', title: 'It blocked a column that gave the answer away', text: 'Titanic’s “alive” column is the outcome in words. Alone it scores a perfect 1.000, so the agent removed it and said why.', call: 'See the blocked leak' },
    { key: 'bank', title: 'It noticed that −1 was not a number', text: 'In the bank data, 82% of customers show “−1 days since last contact”. That means never contacted, so the agent treats it as a flag, not a quantity.', call: 'See the bank run' },
    { key: 'sales', title: 'It refused to sell a useless model', text: 'The shop sales table turned out to be random. The agent’s verdict is “No usable signal found”, not a decorated score.', call: 'See the refusal' },
  ]
  return (
    <section className="band leaf"><div className="wrap">
      <h2>Three things it caught</h2>
      <div className="stories">{stories.map(s => <article key={s.key}><h3>{s.title}</h3><p>{s.text}</p><button className="link" onClick={() => open(s.key)}>{s.call}</button></article>)}</div>
    </div></section>
  )
}

const SYSTEMS = ['AutoML Agent', 'FLAML', 'Random forest', 'Version 1']

function Benchmark() {
  const { tables, wins, seeds } = benchmark as Json
  return (
    <section className="band" id="benchmark"><div className="wrap">
      <h2>{benchmark.headline}</h2>
      <p className="lead">{tables.length} public tables, {seeds} random splits each. Every tool trained on 75% of the rows and was scored on the rest. FLAML is Microsoft’s open-source AutoML library, given the same time as the agent.</p>
      <div className="scroll"><table className="benchmark">
        <thead><tr><th scope="col">Table</th><th scope="col">Measure</th>{SYSTEMS.map(s => <th scope="col" key={s}>{s}</th>)}</tr></thead>
        <tbody>
          {tables.map((t: Json) => <tr key={t.name}><th scope="row">{t.name}<small>{t.rows.toLocaleString('en')} rows</small></th><td>{t.metric}</td>{SYSTEMS.map(s => <td key={s} className={t.best.includes(s) ? 'best' : ''}>{t.scores[s] === null ? 'failed' : t.scores[s].toFixed(3)}</td>)}</tr>)}
          <tr className="sum"><th scope="row">Average rank</th><td>lower is better</td>{SYSTEMS.map(s => <td key={s}>{wins[s].toFixed(2)}</td>)}</tr>
        </tbody>
      </table></div>
      <p className="note">Bold marks every score within 0.002 of the best. {benchmark.reading}</p>
    </div></section>
  )
}

function Architecture() {
  return (
    <section className="band leaf"><div className="wrap">
      <h2>One engine, two ways to run it</h2>
      <div className="editions">
        <article><h3>In your browser</h3><p>This website. Free to host, because each visitor brings their own computer. A thousand people training at once cost the same as one.</p>
          <ol className="flow"><li>React interface</li><li>Web Worker</li><li>Python in WebAssembly</li><li className="core">automl_agent engine</li></ol></article>
        <article><h3>On your servers</h3><p>For bigger files, teams and live prediction endpoints. API and worker copies can be added or removed as load changes.</p>
          <ol className="flow"><li>Streamlit, or any HTTP client</li><li>FastAPI, any number of copies</li><li>Redis queue</li><li>Celery workers</li><li className="core">automl_agent engine</li><li>Sharded PostgreSQL and encrypted files</li></ol></article>
      </div>
    </div></section>
  )
}

const CHANGES = [
  ['The best model was picked on the test rows, which flatters the score', 'Test rows are sealed and scored once'],
  ['Category codes were not saved, so text columns broke new predictions', 'One saved pipeline handles training and prediction'],
  ['Scaling was learned from all rows, test rows included', 'Everything learned stays inside each training fold'],
  ['Training blocked the web server', 'Celery workers train in the background, with live progress'],
  ['The language model wrote the insights, and nothing worked without a key', 'Tools compute every number. A language model is optional'],
  ['The demo needed a server and a database', 'The full engine runs on GitHub Pages'],
]

function Rebuilt() {
  return (
    <section className="band"><div className="wrap">
      <h2>What changed since version 1</h2>
      <div className="scroll"><table className="changes"><thead><tr><th scope="col">Version 1</th><th scope="col">Now</th></tr></thead><tbody>{CHANGES.map(([a, b]) => <tr key={a}><td>{a}</td><td>{b}</td></tr>)}</tbody></table></div>
    </div></section>
  )
}
