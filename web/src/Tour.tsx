import { useEffect } from 'react'

export const STEPS = [
  { tab: 'Data', target: 't-quality', title: 'It reads the table first', text: 'The agent works out what each column is, scores the data out of 100 and lists what is wrong, before any model exists. Here it finds copied rows and a column that is mostly empty.' },
  { tab: 'Decisions', target: 't-leak', title: 'It catches a cheat', text: 'The column “alive” repeats the answer in words. A careless tool would report a perfect score. The agent tests every column alone, blocks this one, and tells you how to overrule it.' },
  { tab: 'Decisions', target: 't-clean', title: 'Every choice has a reason', text: 'Test rows are set aside before anything is learned. After that, each cleaning step says what was done and why.' },
  { tab: 'Models', target: 't-race', title: 'Models race, then the best are tuned', text: 'Seven families start. On larger tables the weak ones stop early. Optuna tunes the two leaders, and a blend is kept only if it clearly wins.' },
  { tab: 'Results', target: 't-verdict', title: 'One honest score', text: 'The sealed test rows are opened once. You get the score, a 95% interval and a plain verdict. On random data the verdict is “No usable signal found”. Try the shop sales sample to see it.' },
  { tab: 'Results', target: 't-threshold', title: 'You decide which mistake is worse', text: 'Move the line, or enter what each mistake costs. The cheapest threshold is worked out from the test rows.' },
  { tab: 'Predict', target: 't-predict', title: 'It predicts new data', text: 'Load a file of rows it has never seen and get it back with predictions added. These 157 passengers were hidden from the system before training. The real outcomes are used only to count how often it was right.' },
  { tab: 'Explain', target: 't-row', title: 'Any prediction can be taken apart', text: 'Shapley values split the prediction between the columns, and the steps add up exactly. Next to it, the agent looks for the smallest change that would flip the answer.' },
  { tab: 'Trust', target: 't-conformal', title: 'It knows when it is unsure', text: 'Conformal prediction marks the rows that need a person. Below it are checks for fairness, missing values and drift.' },
  { tab: 'Export', target: 't-verify', title: 'The code is yours, and it is checked', text: 'The exported script reproduces the reported score to six decimals. The cleaning, feature and model code you see is the code that ran.' },
  { tab: 'Results', target: 't-chat', title: 'Now ask it something', text: 'Press “Start the live engine”. Python downloads into this tab, trains on your click and answers your own questions. Your data never leaves your computer.' },
]

export function Tour({ step, onMove, ready }: { step: number; onMove: (n: number | null) => void; ready: boolean }) {
  const s = STEPS[step]
  useEffect(() => {
    if (!ready) return
    const wait = setTimeout(() => {
      const node = document.getElementById(s.target)
      node?.classList.add('spot')
      node?.scrollIntoView({ block: 'center', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' })
    }, 60)
    return () => { clearTimeout(wait); document.querySelectorAll('.spot').forEach(n => n.classList.remove('spot')) }
  }, [s, ready])
  useEffect(() => {
    const keys = (e: KeyboardEvent) => { if (e.key === 'Escape') onMove(null) }
    addEventListener('keydown', keys)
    return () => removeEventListener('keydown', keys)
  }, [onMove])
  return (
    <section className="tour" aria-label="Guided tour" aria-live="polite">
      <progress max={STEPS.length} value={step + 1} aria-label={`Step ${step + 1} of ${STEPS.length}`} />
      <h2>{s.title}</h2><p>{s.text}</p>
      <div><button className="link" onClick={() => onMove(null)}>Close the tour</button><span><button className="chip" disabled={!step} onClick={() => onMove(step - 1)}>Back</button><button className="primary" onClick={() => onMove(step + 1 < STEPS.length ? step + 1 : null)}>{step + 1 < STEPS.length ? 'Next' : 'Finish'}</button></span></div>
    </section>
  )
}
