import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from 'react'
import { Block } from './blocks'
import { engine, PREVIEW } from './engine'
import { megabytes } from './format'
import { askModel, PROVIDERS, type Provider } from './llm'
import { DataPanel, DecisionsPanel, ExplainPanel, ExportPanel, ModelsPanel, PredictPanel, Progress, ResultsPanel, TrustPanel } from './panels'
import { STEPS, Tour } from './Tour'
import type { Demo, Json, Overview, Reply, Report } from './types'

export const SAMPLES = [
  { key: 'titanic', name: 'Titanic passengers', file: 'titanic.csv', target: 'survived', note: '891 rows. One column gives the answer away.' },
  { key: 'bank', name: 'Bank marketing calls', file: 'bank_marketing_5000.csv', target: 'y', note: '5,000 rows. A hidden code and a suspicious column.' },
  { key: 'penguins', name: 'Penguin species', file: 'penguins.csv', target: 'species', note: '344 rows, three outcomes.' },
  { key: 'sales', name: 'Shop sales', file: 'sales_data.csv', target: 'monthly_sales', note: '500 rows. Watch it refuse to pretend.' },
]
const TABS = ['Data', 'Decisions', 'Models', 'Results', 'Predict', 'Explain', 'Trust', 'Export'] as const
type Tab = (typeof TABS)[number]
type Turn = { from: 'you' | 'agent'; text: string; reply?: Reply }
interface Run { stage: string; race: Json[]; tune: Json[]; decisions: Json[] }
const IDLE = 'Starting'

export function Lab({ start, startTour, onLeaveTour, file: given }: { start: string; startTour: boolean; onLeaveTour: () => void; file: File | null }) {
  const status = useSyncExternalStore(engine.subscribe, engine.snapshot)
  const [demo, setDemo] = useState<Demo | null>(null)
  const [overview, setOverview] = useState<Overview | null>(null)
  const [report, setReport] = useState<Report | null>(null)
  const [live, setLive] = useState(false)
  const [tab, setTab] = useState<Tab>('Results')
  const [run, setRun] = useState<Run | null>(null)
  const [turns, setTurns] = useState<Turn[]>([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [budget, setBudget] = useState('quick')
  const [provider, setProvider] = useState<Provider | null>(null)
  const [step, setStep] = useState<number | null>(startTour ? 0 : null)
  const [dragging, setDragging] = useState(false)
  const source = useRef<{ name: string; data: ArrayBuffer; target?: string } | null>(null)
  const wanted = useRef('') // the newest request wins when a person clicks quickly

  const openSample = useCallback(async (key: string) => {
    const sample = SAMPLES.find(s => s.key === key)!
    wanted.current = key
    setError('')
    try {
      const loaded: Demo = await (await fetch(new URL(`demos/${key}.json`, document.baseURI))).json()
      if (wanted.current !== key) return
      source.current = { name: sample.file, data: new ArrayBuffer(0), target: sample.target }
      setDemo(loaded); setOverview(loaded.overview); setReport(loaded.result); setLive(false); setRun(null)
      setTurns([{ from: 'agent', text: `This is a recorded run: ${sample.name}. ${loaded.result.verdict.title}: ${loaded.result.verdict.text}` }])
    } catch { setError('The sample could not be loaded. Check your connection and try again.') }
  }, [])

  const onEvent = useCallback((event: string, data: Json) => setRun(r => {
    const now = r ?? { stage: IDLE, race: [], tune: [], decisions: [] }
    if (event === 'stage') return { ...now, stage: data.text }
    if (event === 'race') return { ...now, race: [...now.race, data] }
    if (event === 'tune') return { ...now, tune: [...now.tune, data] }
    if (event === 'decision') return { ...now, decisions: [...now.decisions, data] }
    return now
  }), [])

  const openFile = useCallback(async (name: string, data: ArrayBuffer, target?: string) => {
    const mark = `${name}-${Date.now()}`
    wanted.current = mark
    source.current = { name, data: data.slice(0), target }
    setBusy(true); setError(''); setRun(null)
    try {
      const loaded: Overview = await engine.call('load', { name }, { file: data })
      if (target) await engine.call('tool', { name: 'set_target', args: { column: target } })
      if (wanted.current !== mark) return false
      const latest: Overview = target ? await engine.call('overview') : loaded
      setDemo(null); setReport(null); setTab('Data'); setOverview(latest)
      setLive(true)
      const guess = loaded.profile.target_suggestions[0]
      setTurns([{ from: 'agent', text: `${name} is loaded. ${target ? `I will predict ${target}.` : guess ? `I would predict ${guess.name}, because ${guess.why}. Pick another column above if that is wrong.` : 'Choose the column to predict.'} Ask me about the data, or press Train.` }])
      return true
    } catch (e) { setError((e as Error).message); return false } finally { setBusy(false) }
  }, [])

  const train = useCallback(async (size: string) => {
    setBusy(true); setError(''); setRun({ stage: IDLE, race: [], tune: [], decisions: [] })
    try {
      const result: Report = await engine.call('train', { budget: size }, { onEvent })
      setReport(result); setDemo(null); setOverview(await engine.call('overview')); setTab('Results')
      setTurns(t => [...t, { from: 'agent', text: `${result.verdict.title}. ${result.verdict.text}` }])
    } catch (e) {
      const text = (e as Error).message
      setError(text === 'Stopped.' ? '' : text)
    } finally { setRun(null); setBusy(false) }
  }, [onEvent])

  /** Replace the recorded run with a real one: load the same file into the engine and train on it. */
  const goLive = useCallback(async () => {
    const now = source.current
    if (!now) return
    const data = now.data.byteLength ? now.data.slice(0) : await (await fetch(new URL(`data/${now.name}`, document.baseURI))).arrayBuffer()
    if (await openFile(now.name, data, now.target)) await train('quick')
  }, [openFile, train])

  useEffect(() => { if (given) given.arrayBuffer().then(d => openFile(given.name, d)); else openSample(start) }, [start, given, openSample, openFile])
  useEffect(() => { if (startTour) { setStep(0); setTab(STEPS[0].tab as Tab); openSample('titanic') } }, [startTour, openSample])

  const ask = useCallback(async (text: string) => {
    text = text.trim()
    if (!text) return
    setTurns(t => [...t, { from: 'you', text }])
    if (!live) {
      const known = demo?.chat.find(c => c.question.toLowerCase() === text.toLowerCase())
      setTurns(t => [...t, known ? { from: 'agent', text: known.answer.text, reply: known.answer } : { from: 'agent', text: 'This is a recorded run, so I can only repeat the answers below. Start the live engine and I can answer anything.' }])
      return
    }
    setBusy(true)
    try {
      const history = turns.map(t => ({ role: t.from === 'you' ? 'user' : 'assistant', content: t.text }))
      const reply: Reply = provider ? await askModel(provider, text, history, onEvent) : await engine.call('ask', { text }, { onEvent })
      setTurns(t => [...t, { from: 'agent', text: reply.text, reply }])
      if (reply.changed.includes('settings')) setOverview(await engine.call('overview'))
      if (reply.changed.includes('result')) { setReport(await engine.call('result')); setTab('Results') }
    } catch (e) { setTurns(t => [...t, { from: 'agent', text: (e as Error).message }]) } finally { setRun(null); setBusy(false) }
  }, [live, demo, provider, onEvent, turns])

  const stop = async () => {
    const now = source.current
    engine.stop()
    if (now) { const data = now.data.byteLength ? now.data.slice(0) : await (await fetch(new URL(`data/${now.name}`, document.baseURI))).arrayBuffer(); openFile(now.name, data, overview?.target ?? undefined) }
  }
  const pickFile = async (file?: File | null) => { if (file) openFile(file.name, await file.arrayBuffer()) }
  const setTarget = async (column: string) => {
    if (source.current) source.current.target = column
    setOverview(await engine.call('tool', { name: 'set_target', args: { column } }).then(() => engine.call('overview')))
  }
  const moveTour = (n: number | null) => {
    setStep(n)
    if (n === null) return onLeaveTour()
    setTab(STEPS[n].tab as Tab)
  }

  const loading = status.state === 'downloading' || status.state === 'starting'
  const props = { overview: overview!, report: report!, demo, live, onAsk: ask, goLive }
  return (
    <main className="lab" onDragOver={e => { e.preventDefault(); setDragging(true) }} onDragLeave={e => { if (e.currentTarget === e.target) setDragging(false) }} onDrop={e => { e.preventDefault(); setDragging(false); pickFile(e.dataTransfer.files[0]) }}>
      <div className={`toolbar ${dragging ? 'dragging' : ''}`}>
        <label>Table
          <select value={demo?.key ?? (overview ? 'own' : '')} onChange={e => e.target.value !== 'own' && openSample(e.target.value)} disabled={busy}>
            {!demo && overview && <option value="own">{overview.load.name}</option>}
            {SAMPLES.map(s => <option key={s.key} value={s.key}>{s.name}</option>)}
          </select>
        </label>
        <label className="file">Use my own file<input type="file" accept=".csv,.tsv,.txt" disabled={busy} onChange={e => { pickFile(e.target.files?.[0]); e.target.value = '' }} /></label>
        <label>Predict
          <select value={overview?.target ?? ''} disabled={!live || busy} onChange={e => setTarget(e.target.value)}>{overview?.profile.columns.map(c => <option key={c.name}>{c.name}</option>)}</select>
        </label>
        <label>Effort<select value={budget} onChange={e => setBudget(e.target.value)} disabled={busy}><option value="quick">Quick, about a minute</option><option value="balanced">Balanced, a few minutes</option><option value="thorough">Thorough, 10+ minutes</option></select></label>
        <button className="primary" id="t-train" disabled={busy || !overview} onClick={() => (live ? train(budget) : goLive())}>{live ? 'Train' : 'Train it live'}</button>
        <button className="link" onClick={() => { openSample('titanic'); moveTour(0) }}>Take the tour</button>
      </div>

      {loading && <div className="engine-status" role="status"><progress max={status.total || 1} value={status.state === 'starting' ? undefined : status.received} />
        <span>{status.state === 'starting' ? 'Starting Python in this tab…' : `Downloading the engine: ${megabytes(status.received)} of ${status.total ? megabytes(status.total) : '42'} MB. Your browser keeps it for next time.`}</span></div>}
      {status.state === 'failed' && <p className={`${PREVIEW ? 'needs' : 'error'} banner`} role="alert">{status.message?.replace(/[.]?$/, '.')}{!PREVIEW && ' The recorded samples still work.'}</p>}
      {error && status.state !== 'failed' && <p className="error banner" role="alert">{error}</p>}

      <div className="bench">
        <Chat turns={turns} busy={busy && !run} questions={live ? (report ? ['Which columns matter most?', 'Explain row 5', 'Would more data help?', 'Help'] : ['What is in this data?', 'Find groups', 'Help']) : demo?.chat.map(c => c.question) ?? []} onAsk={ask} live={live} goLive={goLive} provider={provider} setProvider={setProvider} blocked={busy} />
        <div className="work">
          <div className="tabs" role="tablist" aria-label="Views">{TABS.map(t => <button key={t} role="tab" aria-selected={tab === t} disabled={!run && !report && t !== 'Data'} onClick={() => setTab(t)}>{t}</button>)}</div>
          <div role="tabpanel" aria-label={tab}>
            {run ? <Progress {...run} onStop={stop} />
              : !overview ? <p className="empty">{busy ? 'Reading the table…' : 'Choose a sample, or drop a CSV file here.'}</p>
              : tab === 'Data' || !report ? <DataPanel overview={overview} onAsk={ask} />
              : tab === 'Decisions' ? <DecisionsPanel {...props} />
              : tab === 'Models' ? <ModelsPanel {...props} />
              : tab === 'Results' ? <ResultsPanel key={report.seconds} {...props} />
              : tab === 'Predict' ? <PredictPanel {...props} />
              : tab === 'Explain' ? <ExplainPanel {...props} />
              : tab === 'Trust' ? <TrustPanel {...props} />
              : <ExportPanel {...props} />}
          </div>
        </div>
      </div>
      {step !== null && <Tour step={step} onMove={moveTour} ready={demo?.key === 'titanic'} />}
    </main>
  )
}

function Chat({ turns, busy, questions, onAsk, live, goLive, provider, setProvider, blocked }: { turns: Turn[]; busy: boolean; blocked: boolean; questions: string[]; onAsk: (t: string) => void; live: boolean; goLive: () => void; provider: Provider | null; setProvider: (p: Provider | null) => void }) {
  const [text, setText] = useState('')
  const [settings, setSettings] = useState(false)
  const end = useRef<HTMLDivElement>(null)
  useEffect(() => { const box = end.current; if (box) box.scrollTop = turns.length > 1 ? box.scrollHeight : 0 }, [turns, busy])
  return (
    <aside className="chat" id="t-chat" aria-label="Chat with the agent">
      <header><h2>Ask the agent</h2><button className="link" aria-expanded={settings} onClick={() => setSettings(!settings)}>{provider ? provider.name : 'Add a language model'}</button></header>
      {settings && <ModelSettings provider={provider} onSave={p => { setProvider(p); setSettings(false) }} />}
      <div className="turns" ref={end} role="log">
        {turns.map((t, i) => (
          <div key={i} className={`turn ${t.from}`}>
            <p>{t.text}</p>
            {t.reply?.blocks.map((b, j) => <Block key={j} b={b} onAsk={onAsk} />)}
            {t.reply?.note && <small>{t.reply.note}</small>}
            {!!t.reply?.trace.length && <details><summary>How I got this</summary>{t.reply.trace.map((c, j) => <code key={j}>{c.tool}({Object.entries(c.args).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(', ')})</code>)}</details>}
          </div>
        ))}
        {busy && <div className="turn agent"><p className="thinking">Working…</p></div>}
      </div>
      <div className="chips">{questions.map(q => <button key={q} className="chip" disabled={blocked} onClick={() => onAsk(q)}>{q}</button>)}</div>
      {live ? <form onSubmit={e => { e.preventDefault(); if (!blocked) { onAsk(text); setText('') } }}>
        <input id="question" aria-label="Your question" placeholder="Average fare by class" value={text} onChange={e => setText(e.target.value)} autoComplete="off" /><button className="primary" disabled={blocked || !text.trim()}>Ask</button></form>
        : <button className="primary" disabled={blocked} onClick={goLive}>Start the live engine to ask anything</button>}
    </aside>
  )
}

function ModelSettings({ provider, onSave }: { provider: Provider | null; onSave: (p: Provider | null) => void }) {
  const [kind, setKind] = useState('groq')
  const [draft, setDraft] = useState<Provider>(provider ?? { ...PROVIDERS.groq, key: '' })
  return (
    <form className="model-settings" onSubmit={e => { e.preventDefault(); onSave(draft) }}>
      <p>The built-in planner needs no key. A language model understands freer wording. It receives column names and the results of the tools it calls, which can include single rows that you ask about. Your key stays in this tab and is forgotten when you close it.</p>
      <label>Service<select value={kind} onChange={e => { setKind(e.target.value); setDraft({ ...PROVIDERS[e.target.value], key: '' }) }}>{Object.entries(PROVIDERS).map(([k, p]) => <option key={k} value={k}>{p.name}</option>)}</select></label>
      <label>Address<input value={draft.url} onChange={e => setDraft({ ...draft, url: e.target.value })} required type="url" /></label>
      <label>Model<input value={draft.model} onChange={e => setDraft({ ...draft, model: e.target.value })} required /></label>
      {kind !== 'ollama' && <label>API key<input type="password" autoComplete="off" value={draft.key} onChange={e => setDraft({ ...draft, key: e.target.value })} /></label>}
      <div><button className="primary">Use this model</button>{provider && <button type="button" className="link" onClick={() => onSave(null)}>Go back to the built-in planner</button>}</div>
    </form>
  )
}
