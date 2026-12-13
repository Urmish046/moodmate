import { AlertTriangle, Clock3, Sparkles } from 'lucide-react'
import ConfidenceBars from './ConfidenceBars'
import TokenHighlight from './TokenHighlight'
import { label } from './ModelSelector'
export default function ResultCard({ result, modality }) {
 const overlayUrl=result.explanation?.overlay_png?`data:image/png;base64,${result.explanation.overlay_png}`:null
 return <article className="result-card"><div className="result-head"><div><span className="eyebrow">{label(result.model)}</span><h3>{result.prediction}</h3></div><div className="result-score">{(result.confidence*100).toFixed(1)}<small>%</small><span>confidence</span></div></div>
 {result.low_confidence&&<div className="low-warning"><AlertTriangle size={15}/> Low confidence — interpret this result carefully.</div>}
 <div className="result-meta"><span><Clock3 size={14}/> {result.latency_ms} ms</span><span><Sparkles size={14}/> {result.explanation?.method||'Model output'}</span></div><ConfidenceBars probabilities={result.probabilities}/>
 {result.warnings?.map((w,i)=><p className="warning-line" key={i}>{w}</p>)}
 {modality==='text'&&result.explanation?.tokens&&<section className="explanation"><h4>Token importance</h4><TokenHighlight explanation={result.explanation}/></section>}
 {modality==='face'&&overlayUrl&&<section className="explanation"><h4>Grad-CAM focus</h4><img className="gradcam" src={overlayUrl} alt="Grad-CAM heatmap overlay"/></section>}
 </article>
}
