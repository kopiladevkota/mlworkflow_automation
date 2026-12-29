// Draws the structured parts of a chat answer.
import { Bars, Heatmap, Histogram, Lines, Scatter, Table, Waterfall } from './charts'
import { num, pct } from './format'
import type { Decision, Json } from './types'

export const ICONS: Record<string, string> = { good: '✓', info: 'i', warning: '!', critical: '×' }

export function DecisionList({ items, onAsk }: { items: Decision[]; onAsk?: (text: string) => void }) {
  return (
    <ol className="decisions">
      {items.map((d, i) => (
        <li key={i} className={d.level}>
          <i aria-label={d.level}>{ICONS[d.level]}</i>
          <div><b>{d.title}</b><p>{d.reason}</p>{d.question && <Suggestion text={d.question} onAsk={onAsk} />}</div>
        </li>
      ))}
    </ol>
  )
}

/** Turns "If X is not known in advance, say: drop X" into a sentence and a button that says it. */
function Suggestion({ text, onAsk }: { text: string; onAsk?: (text: string) => void }) {
  const [reason, command] = text.split(', say: ')
  return onAsk && command ? <p className="suggestion">{reason}: <button className="chip" onClick={() => onAsk(command.replace(/\.$/, ''))}>{command.replace(/\.$/, '')}</button></p> : <p>{text}</p>
}

export function Code({ text }: { text: string }) {
  return <pre tabIndex={0}><code>{text.split('\n').map((line, i) => <span key={i} className={/^\s*#/.test(line) ? 'comment' : undefined}>{line + '\n'}</span>)}</code></pre>
}

export function Counterfactual({ c }: { c: Json }) {
  if (!c.found) return <p>No change to up to three columns flips this row. The model is firm about it.</p>
  return (
    <div className="flip">
      {c.changes.map((x: Json) => <div key={x.column}><span>{x.column}</span><s>{num(x.from)}</s><b>{num(x.to)}</b></div>)}
      <p>Chance of {c.positive}: {pct(c.start, 1)} becomes {pct(c.end, 1)}, so the answer changes from <b>{c.from_class}</b> to <b>{c.to_class}</b>.</p>
    </div>
  )
}

export function FairnessTable({ f }: { f: Json }) {
  if (f.groups[0].selected !== undefined) return <Table columns={['Group', 'Rows', 'Real rate', 'Selected', 'Found', 'False alarms']} rows={f.groups.map((g: Json) => [g.group, g.rows, pct(g.actual_rate), pct(g.selected), pct(g.found), pct(g.false_alarm)])} />
  if (f.groups[0].accuracy !== undefined) return <Bars format="percent" max={1} items={f.groups.map((g: Json) => ({ label: g.group, value: g.accuracy, note: `${g.rows} rows` }))} />
  return <Table columns={['Group', 'Rows', 'Average error', 'Average bias']} rows={f.groups.map((g: Json) => [g.group, g.rows, num(g.error), num(g.bias)])} />
}

export function Groups({ b }: { b: Json }) {
  return (
    <>
      <Scatter label={`Rows in ${b.k} groups, flattened to two dimensions`} height={240} groups={b.groups.slice(0, 4).map((g: Json) => `Group ${g.group}`)} points={b.points.x.map((x: number, i: number) => ({ x, y: b.points.y[i], group: b.points.group[i] - 1 }))} />
      {b.groups.map((g: Json) => <p key={g.group}><b>Group {g.group}</b> ({pct(g.share)}): {g.traits.join(', ') || 'close to the average'}.</p>)}
    </>
  )
}

export function Dependence({ d, percent }: { d: Json; percent: boolean }) {
  const show = (v: number) => (percent ? pct(v) : num(v, 1))
  if (!d.numeric) return <Bars format={percent ? 'percent' : 'number'} max={percent ? 1 : undefined} items={d.grid.map((g: string, i: number) => ({ label: g, value: d.mean[i] }))} />
  return <Lines label={`Average prediction as ${d.column} changes`} height={200} xLabel={d.column} format={show} series={[{ name: 'Average prediction', points: d.grid.map((x: number, i: number) => ({ x, y: d.mean[i], low: d.low[i], high: d.high[i] })) }]} />
}

export function Block({ b, onAsk }: { b: Json; onAsk: (text: string) => void }) {
  switch (b.type) {
    case 'bars': return <figure><figcaption>{b.title}</figcaption><Bars items={b.items} format={b.format} max={b.max ?? undefined} /></figure>
    case 'table': return <Table columns={b.columns} rows={b.rows} />
    case 'issues': return b.items.length ? <ul className="plain">{b.items.map((i: Json) => <li key={i.title}><b>{i.title}.</b> {i.detail}</li>)}</ul> : null
    case 'decisions': return b.items.length ? <DecisionList items={b.items} onAsk={onAsk} /> : null
    case 'list': return <ul className="plain">{b.items.map((t: string) => <li key={t}>{t}</li>)}</ul>
    case 'suggestions': return <div className="chips">{b.items.map((t: string) => <button key={t} className="chip" onClick={() => onAsk(t)}>{t}</button>)}</div>
    case 'code': return <Code text={b.code} />
    case 'column': return b.column.histogram ? <Histogram {...b.column.histogram} name={b.column.name} /> : b.column.top ? <Bars items={b.column.top.slice(0, 8).map((t: Json) => ({ label: t.value, value: t.count }))} /> : null
    case 'shap': return <Waterfall base={b.base} value={b.value} parts={b.parts} percent={!!b.focus} limit={6} />
    case 'counterfactual': return <Counterfactual c={b} />
    case 'fairness': return <FairnessTable f={b} />
    case 'dependence': return <Dependence d={b} percent={b.classes} />
    case 'groups': return <Groups b={b} />
    case 'curve': return <Lines label="Score against training rows" height={190} xLabel="Training rows" format={v => num(v)} series={[{ name: b.metric, dots: true, points: b.points.map((p: Json) => ({ x: p.rows, y: p.score })) }]} />
    case 'heatmap': return <Heatmap {...b} />
    default: return null
  }
}
