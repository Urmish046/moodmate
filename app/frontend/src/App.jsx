import { useCallback, useEffect, useState } from 'react'
import { getModels } from './api'
import Navbar from './components/Navbar'
import Analyze from './pages/Analyze'
import Benchmarks from './pages/Benchmarks'
export default function App() {
  const [page, setPage] = useState('analyze'), [models, setModels] = useState([]), [error, setError] = useState(''), [supportShown, setSupportShown] = useState(false), [muted, setMuted] = useState(false)
  const markSupportShown = useCallback(() => setSupportShown(true), [])
  useEffect(() => { getModels().then(x => setModels(x.models)).catch(e => setError(e.message)) }, [])
  return <div className="app-shell"><Navbar page={page} onNavigate={setPage} />{error && <div className="page-wrap"><div className="notice error">{error}</div></div>}{page === 'analyze' ? <Analyze models={models} supportShown={supportShown} onSupportShown={markSupportShown} muted={muted} onToggleMute={() => setMuted(value => !value)} /> : <Benchmarks models={models} />}<footer className="footer">MoodMate <span>·</span> Built for thoughtful emotion research</footer></div>
}
