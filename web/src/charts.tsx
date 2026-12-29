import { useId, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import { compact, num, pct } from './format'
import type { Json } from './types'

export const COLORS = ['var(--c1)', 'var(--c2)', 'var(--c3)']

function useWidth(fallback = 520) {
  const ref = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(fallback)
  useLayoutEffect(() => {
    const node = ref.current
    if (!node) return
    const watch = new ResizeObserver(() => setWidth(Math.max(200, node.clientWidth)))
    watch.observe(node)
    return () => watch.disconnect()
  }, [])
  return [ref, width] as const
}

const scale = (a: number, b: number, from: number, to: number) => (v: number) => from + ((v - a) / (b - a || 1)) * (to - from)

export function ticks(low: number, high: number, count = 4): number[] {
  const raw = (high - low || 1) / count
  const power = 10 ** Math.floor(Math.log10(raw))
  const step = [1, 2, 2.5, 5, 10].map(m => m * power).find(s => s >= raw)!
  const result = []
  for (let v = Math.ceil(low / step - 1e-9) * step; v <= high + step * 1e-6; v += step) result.push(Number(v.toPrecision(10)))
  return result
}

/** Horizontal bars. Works for positive and negative values. Values are printed, so no hover is needed to read them. */
export function Bars({ items, format = 'number', max, highlight }: { items: { label: string; value: number; error?: number; note?: string }[]; format?: string; max?: number; highlight?: string }) {
  const values = items.map(i => i.value)
  const low = Math.min(0, ...values)
  const high = max ?? Math.max(1e-12, ...values.map((v, i) => v + (items[i].error ?? 0)))
  const span = high - low || 1
  const show = (v: number) => (format === 'percent' ? pct(v, v < 0.1 && v > 0 ? 1 : 0) : Math.abs(v) < 0.001 ? '0' : num(v))
  return (
    <ul className="bars">
      {items.map(item => (
        <li key={item.label} title={item.error ? `${item.label}: ${show(item.value)} ± ${show(item.error)}` : undefined}>
          <span className="bar-label">{item.label}{item.note && <small>{item.note}</small>}</span>
          <span className="bar-track">
            <span className={`bar-fill ${highlight && highlight !== item.label ? 'quiet' : ''}`} style={{ left: `${(100 * (Math.min(0, item.value) - low)) / span}%`, width: `${(100 * Math.abs(item.value)) / span}%` }} />
            {item.error ? <span className="bar-error" style={{ left: `${(100 * (item.value - item.error - low)) / span}%`, width: `${(200 * item.error) / span}%` }} /> : null}
          </span>
          <span className="bar-value">{show(item.value)}</span>
        </li>
      ))}
    </ul>
  )
}

export interface Series { name: string; points: { x: number; y: number; low?: number; high?: number }[]; color?: string; quiet?: boolean; dots?: boolean; step?: boolean }

export function Lines({ series, height = 220, xLabel, yLabel, x: xRange, y: yRange, diagonal, format = compact, xFormat = compact, mark, label }: {
  series: Series[]; height?: number; xLabel?: string; yLabel?: string; x?: [number, number]; y?: [number, number]; diagonal?: string; format?: (v: number) => string; xFormat?: (v: number) => string; mark?: { x: number; text: string }; label: string
}) {
  const [ref, width] = useWidth()
  const [hover, setHover] = useState<number | null>(null)
  const all = series.flatMap(s => s.points)
  if (!all.length) return null
  const [x0, x1] = xRange ?? [Math.min(...all.map(p => p.x)), Math.max(...all.map(p => p.x))]
  let [y0, y1] = yRange ?? [Math.min(...all.map(p => p.low ?? p.y)), Math.max(...all.map(p => p.high ?? p.y))]
  if (!yRange) { const pad = (y1 - y0 || Math.abs(y1) || 1) * 0.12; y0 -= pad; y1 += pad }
  const left = 52, right = 24, top = 10, bottom = xLabel ? 42 : 26
  const sx = scale(x0, x1, left, width - right), sy = scale(y0, y1, height - bottom, top)
  const path = (s: Series) => s.points.map((p, i) => `${i ? (s.step ? `H${sx(p.x)}V` : 'L') : 'M'}${i && s.step ? '' : `${sx(p.x)},`}${sy(p.y)}`).join('')
  const near = hover === null ? null : series.map(s => ({ s, p: s.points.reduce((a, b) => (Math.abs(b.x - hover) < Math.abs(a.x - hover) ? b : a), s.points[0]) }))
  return (
    <div className="chart" ref={ref}>
      {series.length > 1 && <Legend items={series.map((s, i) => ({ name: s.name, color: s.color ?? COLORS[i % 3] }))} />}
      <svg width={width} height={height} role="img" aria-label={label}
        onPointerMove={e => setHover(x0 + ((e.clientX - e.currentTarget.getBoundingClientRect().left - left) / (width - left - right)) * (x1 - x0))} onPointerLeave={() => setHover(null)}>
        {ticks(y0, y1).map(t => <g key={t}><line x1={left} x2={width - right} y1={sy(t)} y2={sy(t)} className="grid" /><text x={left - 8} y={sy(t) + 4} textAnchor="end">{format(t)}</text></g>)}
        {ticks(x0, x1, width < 420 ? 3 : 5).map(t => <text key={t} x={sx(t)} y={height - bottom + 17} textAnchor="middle">{xFormat(t)}</text>)}
        {xLabel && <text x={(left + width - right) / 2} y={height - 5} textAnchor="middle" className="axis-title">{xLabel}</text>}
        {yLabel && <title>{yLabel}</title>}
        {diagonal && <><line x1={sx(x0)} y1={sy(Math.max(x0, y0))} x2={sx(Math.min(x1, y1))} y2={sy(Math.min(x1, y1))} className="reference" /></>}
        {mark && <g><line x1={sx(mark.x)} x2={sx(mark.x)} y1={top} y2={height - bottom} className="reference" /><text x={sx(mark.x) + (mark.x > (x0 + x1) / 2 ? -6 : 6)} y={top + 11} textAnchor={mark.x > (x0 + x1) / 2 ? 'end' : 'start'} className="strong">{mark.text}</text></g>}
        {series.map((s, i) => {
          const color = s.color ?? COLORS[i % 3]
          const band = s.points.some(p => p.low !== undefined)
          return (
            <g key={s.name}>
              {band && <path d={`M${s.points.map(p => `${sx(p.x)},${sy(p.high ?? p.y)}`).join('L')}L${[...s.points].reverse().map(p => `${sx(p.x)},${sy(p.low ?? p.y)}`).join('L')}Z`} fill={color} opacity=".12" />}
              <path d={path(s)} fill="none" stroke={color} strokeWidth="2" strokeLinejoin="round" strokeLinecap="round" opacity={s.quiet ? 0.45 : 1} />
              {s.dots && s.points.map((p, j) => <circle key={j} cx={sx(p.x)} cy={sy(p.y)} r="4.5" fill={color} className="ring" />)}
            </g>
          )
        })}
        {near && hover! >= x0 && hover! <= x1 && <>
          <line x1={sx(near[0].p.x)} x2={sx(near[0].p.x)} y1={top} y2={height - bottom} className="cursor" />
          {near.map(({ s, p }, i) => <circle key={s.name} cx={sx(p.x)} cy={sy(p.y)} r="4.5" fill={s.color ?? COLORS[i % 3]} className="ring" />)}
        </>}
      </svg>
      {diagonal && <p className="chart-note">Dashed line: {diagonal}</p>}
      {near && hover! >= x0 && hover! <= x1 && (
        <div className="tip" style={{ left: Math.min(width - 170, Math.max(0, sx(near[0].p.x) + 12)), top: 24 }}>
          <b>{xLabel ? `${xLabel}: ` : ''}{xFormat(near[0].p.x)}</b>
          {near.map(({ s, p }) => <span key={s.name}>{series.length > 1 ? `${s.name}: ` : ''}{format(p.y)}</span>)}
        </div>
      )}
    </div>
  )
}

export function Legend({ items }: { items: { name: string; color: string; hollow?: boolean }[] }) {
  return <ul className="legend">{items.map(i => <li key={i.name}><i style={i.hollow ? { boxShadow: `inset 0 0 0 2px ${i.color}` } : { background: i.color }} />{i.name}</li>)}</ul>
}

export function Scatter({ points, height = 300, xLabel, yLabel, diagonal, groups, label }: { points: { x: number; y: number; group?: number }[]; height?: number; xLabel?: string; yLabel?: string; diagonal?: boolean; groups?: string[]; label: string }) {
  const [ref, width] = useWidth()
  const xs = points.map(p => p.x), ys = points.map(p => p.y)
  let [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)]
  if (diagonal) { x0 = y0 = Math.min(x0, y0); x1 = y1 = Math.max(x1, y1) }
  const left = 54, bottom = 42, sx = scale(x0, x1, left, width - 14), sy = scale(y0, y1, height - bottom, 12)
  return (
    <div className="chart" ref={ref}>
      {groups && <Legend items={groups.map((name, i) => ({ name, color: COLORS[i % 3] }))} />}
      <svg width={width} height={height} role="img" aria-label={label}>
        {xLabel && <>
          {ticks(y0, y1).map(t => <g key={t}><line x1={left} x2={width - 14} y1={sy(t)} y2={sy(t)} className="grid" /><text x={left - 8} y={sy(t) + 4} textAnchor="end">{compact(t)}</text></g>)}
          {ticks(x0, x1).map(t => <text key={t} x={sx(t)} y={height - bottom + 17} textAnchor="middle">{compact(t)}</text>)}
          <text x={(left + width) / 2} y={height - 5} textAnchor="middle" className="axis-title">{xLabel}</text>
        </>}
        {diagonal && <line x1={sx(x0)} y1={sy(y0)} x2={sx(x1)} y2={sy(y1)} className="reference" />}
        {points.map((p, i) => <circle key={i} cx={sx(p.x)} cy={sy(p.y)} r="4" fill={p.group === undefined || !groups ? COLORS[0] : p.group < 3 ? COLORS[p.group] : 'var(--muted)'} fillOpacity=".6"><title>{xLabel ? `${xLabel} ${num(p.x)}, ${yLabel} ${num(p.y)}` : `Group ${(p.group ?? 0) + 1}`}</title></circle>)}
      </svg>
    </div>
  )
}

export function Histogram({ counts, edges, name }: { counts: number[]; edges: number[]; name: string }) {
  const top = Math.max(...counts)
  return <div className="histogram" role="img" aria-label={`Distribution of ${name}, from ${num(edges[0])} to ${num(edges[edges.length - 1])}`}>{counts.map((c, i) => <i key={i} style={{ height: `${Math.max(c ? 4 : 0, (100 * c) / top)}%` }} title={`${num(edges[i], 1)} to ${num(edges[i + 1], 1)}: ${c.toLocaleString('en')} rows`} />)}</div>
}

/** One dot per test row and column. Colour runs from low to high values of the column. */
export function Beeswarm({ data, focus }: { data: Record<string, { shap: number[]; rank: (number | null)[]; raw: Json[] }>; focus: string | null }) {
  const [ref, width] = useWidth()
  const names = Object.keys(data)
  const label = width < 480 ? 104 : 150, row = 32, height = names.length * row + 40
  const edge = Math.max(1e-9, ...names.flatMap(n => data[n].shap.map(Math.abs)))
  const sx = scale(-edge, edge, label + 10, width - 12)
  return (
    <div className="chart" ref={ref}>
      <ul className="legend"><li><i style={{ background: 'var(--c2)' }} />Low value</li><li><i style={{ background: 'var(--c1)' }} />High value</li><li><i style={{ background: 'var(--muted)' }} />Category</li></ul>
      <svg width={width} height={height} role="img" aria-label={`Contribution of each column to the prediction${focus ? ` of ${focus}` : ''}, for a sample of test rows`}>
        <line x1={sx(0)} x2={sx(0)} y1="0" y2={height - 30} className="grid" />
        {names.map((name, i) => {
          const used = new Map<number, number>()
          return (
            <g key={name}>
              <text x={label} y={i * row + 20} textAnchor="end" className="strong">{name.length > (label > 120 ? 20 : 13) ? `${name.slice(0, label > 120 ? 19 : 12)}…` : name}</text>
              {data[name].shap.map((v, j) => {
                const slot = Math.round(sx(v) / 5), n = used.get(slot) ?? 0
                used.set(slot, n + 1)
                const rank = data[name].rank[j]
                return <circle key={j} cx={sx(v)} cy={i * row + 16 + (n % 2 ? 1 : -1) * Math.min(12, Math.ceil(n / 2) * 4)} r="3.2" style={{ fill: rank === null ? 'var(--muted)' : `color-mix(in oklab, var(--c1) ${Math.round(100 * rank)}%, var(--c2))` }}><title>{`${name} = ${num(data[name].raw[j])}: ${v > 0 ? '+' : ''}${num(v)}`}</title></circle>
              })}
            </g>
          )
        })}
        <text x={sx(-edge)} y={height - 8} className="axis-title">Pushes down</text>
        <text x={sx(edge)} y={height - 8} textAnchor="end" className="axis-title">Pushes up</text>
      </svg>
    </div>
  )
}

/** From the average prediction to this one, a column at a time. */
export function Waterfall({ base, value, parts, percent, limit = 8 }: { base: number; value: number; parts: { column: string; value: Json; contribution: number }[]; percent: boolean; limit?: number }) {
  const shown = parts.slice(0, limit)
  const rest = parts.slice(limit).reduce((s, p) => s + p.contribution, 0)
  const rows = rest && parts.length > limit ? [...shown, { column: `${parts.length - limit} other columns`, value: null, contribution: rest }] : shown
  let at = base
  const bars = rows.map(r => { const from = at; at += r.contribution; return { ...r, from, to: at } })
  const points = [base, value, ...bars.flatMap(b => [b.from, b.to])]
  const low = Math.min(...points), high = Math.max(...points), span = high - low || 1
  const show = (v: number) => (percent ? pct(v, 1) : compact(v)), left = (v: number) => `${(100 * (v - low)) / span}%`
  return (
    <div className="waterfall">
      <div className="fall-row total"><span>Average prediction</span><span className="fall-track"><i className="fall-pin" style={{ left: left(base) }} /></span><b>{show(base)}</b></div>
      {bars.map(b => (
        <div className="fall-row" key={b.column}>
          <span>{b.column}{b.value !== null && <small>= {num(b.value)}</small>}</span>
          <span className="fall-track"><i className={b.contribution >= 0 ? 'up' : 'down'} style={{ left: left(Math.min(b.from, b.to)), width: `${(100 * Math.abs(b.contribution)) / span}%` }} /></span>
          <b>{b.contribution >= 0 ? '+' : '−'}{percent ? `${(100 * Math.abs(b.contribution)).toFixed(1)}` : compact(Math.abs(b.contribution))}</b>
        </div>
      ))}
      <div className="fall-row total"><span>This prediction</span><span className="fall-track"><i className="fall-pin" style={{ left: left(value) }} /></span><b>{show(value)}</b></div>
    </div>
  )
}

export function Heatmap({ names, matrix }: { names: string[]; matrix: number[][] }) {
  const id = useId()
  const [at, setAt] = useState<[number, number] | null>(null)
  const pairs = names.flatMap((a, i) => names.slice(i + 1).map((b, j) => ({ a, b, v: matrix[i][i + 1 + j] }))).sort((p, q) => q.v - p.v)
  return (
    <div>
      <div className="heatmap" style={{ gridTemplateColumns: `minmax(70px, 130px) repeat(${names.length}, minmax(0, 1fr))` }} role="img" aria-labelledby={id} onPointerLeave={() => setAt(null)}>
        {names.map((a, i) => [
          <span key={a} className="heat-name">{a}</span>,
          ...names.map((b, j) => <i key={a + b} onPointerEnter={() => setAt([i, j])} style={{ background: `color-mix(in oklab, var(--c1) ${Math.round(100 * matrix[i][j] ** 0.8)}%, var(--panel))` }} />),
        ])}
      </div>
      <p id={id} className="chart-note">{at ? `${names[at[0]]} and ${names[at[1]]}: ${matrix[at[0]][at[1]].toFixed(2)}` : pairs.length ? `Strongest pair: ${pairs[0].a} and ${pairs[0].b}, at ${pairs[0].v.toFixed(2)} on a scale from 0 to 1.` : ''}</p>
    </div>
  )
}

export function Table({ columns, rows, stick }: { columns: ReactNode[]; rows: ReactNode[][]; stick?: boolean }) {
  return (
    <div className="scroll"><table className={stick ? 'stick' : ''}><thead><tr>{columns.map((c, i) => <th key={i} scope="col">{c}</th>)}</tr></thead>
      <tbody>{rows.map((r, i) => <tr key={i}>{r.map((c, j) => <td key={j}>{c}</td>)}</tr>)}</tbody></table></div>
  )
}
