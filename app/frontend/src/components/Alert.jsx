import { AlertCircle, CheckCircle2, Info } from 'lucide-react'
export default function Alert({ children, tone = 'info' }) { if (!children) return null; const Icon = tone === 'error' ? AlertCircle : tone === 'success' ? CheckCircle2 : Info; return <div className={`notice ${tone}`}><Icon size={17} /><span>{children}</span></div> }
