import { useCallback, useEffect, useState } from 'react'
import { Home } from './Home'
import { Lab } from './Lab'

const LINKS = { source: 'https://github.com/kopiladevkota', profile: 'https://www.linkedin.com/in/kopila-devkota-830236269' }

export function App() {
  const read = () => (location.hash === '#lab' ? 'lab' : 'home')
  const [view, setView] = useState(read)
  const [sample, setSample] = useState('titanic')
  const [tour, setTour] = useState(false)
  const [file, setFile] = useState<File | null>(null)
  useEffect(() => { const change = () => setView(read()); addEventListener('hashchange', change); return () => removeEventListener('hashchange', change) }, [])
  const go = (key: string, withTour = false, own: File | null = null) => { setSample(key); setTour(withTour); setFile(own); setView('lab'); location.hash = 'lab'; scrollTo(0, 0) }
  const leaveTour = useCallback(() => undefined, [])
  return (
    <>
      <a className="skip" href="#root" onClick={e => { e.preventDefault(); document.querySelector('main')?.scrollIntoView() }}>Skip to content</a>
      <header className="top"><div className="wrap">
        <a className="brand" href="#home" onClick={() => { setView('home'); scrollTo(0, 0) }}><img src="./logo.svg" alt="" width="32" height="32" />AutoML Agent</a>
        <nav aria-label="Main"><a href="#home" aria-current={view === 'home' ? 'page' : undefined}>Overview</a><a href="#lab" aria-current={view === 'lab' ? 'page' : undefined}>Lab</a><a href={LINKS.source}>Code</a></nav>
      </div></header>
      {view === 'lab' ? <Lab key={file ? `${file.name}${file.lastModified}` : sample + tour} start={sample} startTour={tour} onLeaveTour={leaveTour} file={file} /> : <Home open={k => go(k)} tour={() => go('titanic', true)} pickFile={f => go('titanic', false, f)} />}
      <footer><div className="wrap">
        <p><b>Developed by Kopila Devkota</b><br />© 2026 Kopila Devkota. Released under the MIT licence, which requires this credit to stay with every copy.</p>
        <p><a href={LINKS.source}>GitHub</a> <a href={LINKS.profile}>LinkedIn</a></p>
        <p className="note">Sample data: Titanic and Palmer penguins (seaborn-data), Bank Marketing (Moro, Rita and Cortez, UCI, CC BY 4.0). Shop sales is synthetic.</p>
      </div></footer>
    </>
  )
}
