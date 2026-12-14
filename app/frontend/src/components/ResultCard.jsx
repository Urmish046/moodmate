import { AlertTriangle, Clock3, Sparkles } from 'lucide-react'
import ConfidenceBars, { confidencePercent, emotionLabel } from './ConfidenceBars'
import { label } from './ModelSelector'
export default function ResultCard({ result, modality }) {
 const overlayUrl=result.explanation?.overlay_png?`data:image/png;base64,${result.explanation.overlay_png}`:null
 const top = Object.entries(result.probabilities || {}).sort((a,b)=>b[1]-a[1])[0]
 const mismatch = top && String(top[0]).toLowerCase() !== String(result.prediction).toLowerCase()
 if (mismatch) console.warn('Prediction/probability mismatch in result:', result)
 const prediction = mismatch ? top[0] : result.prediction
 const confidence = mismatch ? top[1] : result.confidence
 return <article className={`result-card ${modality === 'face' ? 'face-result-card' : ''} ${mismatch && !result.rule_prediction ? 'result-check' : ''}`}><div className="result-head"><div><span className="eyebrow">{label(result.model)}</span>{result.rule_prediction ? <><h3>{emotionLabel(result.rule_prediction)}</h3><small>Adjusted after a language check</small></> : <><h3>{emotionLabel(prediction)}</h3>{mismatch && <small>Check prediction</small>}</>}</div>{!result.rule_prediction && <div className="result-score">{confidencePercent(confidence)}<span>confidence</span></div>}</div>
 {result.low_confidence&&<div className="low-warning"><AlertTriangle size={15}/> Low confidence — interpret this result carefully.</div>}
 <div className="result-meta"><span><Clock3 size={14}/> {result.latency_ms} ms</span><span><Sparkles size={14}/> {result.explanation?.method||'Model output'}</span></div>{!result.rule_prediction && <ConfidenceBars id={`confidence-bars-${result.model}`} probabilities={result.probabilities}/>}
 {result.warnings?.map((w,i)=><p className="warning-line" key={i}>{w}</p>)}
 {modality==='face'&&overlayUrl&&<section className="explanation"><h4>Grad-CAM focus</h4><img className="gradcam" src={overlayUrl} alt="Grad-CAM heatmap overlay"/></section>}
 </article>
}
