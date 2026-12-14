import { Activity, BarChart3, BrainCircuit } from 'lucide-react'
export default function Navbar({ page, onNavigate }) {
  return <header className="topbar"><button className="brand" onClick={() => onNavigate('analyze')}><span className="brand-mark"><BrainCircuit size={20} /></span><span>Mood<span className="brand-soft">Mate</span><small>EMOTION INTELLIGENCE</small></span></button><nav><button className={page === 'analyze' ? 'nav-link active' : 'nav-link'} onClick={() => onNavigate('analyze')}><Activity size={16} /> Analyze</button><button id="benchmarks-tab" className={page === 'benchmarks' ? 'nav-link active' : 'nav-link'} onClick={() => onNavigate('benchmarks')}><BarChart3 size={16} /> Benchmarks</button></nav><div className="top-status"><i /> Research demo</div></header>
}
