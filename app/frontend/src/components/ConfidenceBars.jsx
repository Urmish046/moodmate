export const emotionLabel = value => ({ joy: 'Joy', happiness: 'Joy', happy: 'Joy', sadness: 'Sadness', sad: 'Sadness', anger: 'Anger', angry: 'Anger', fear: 'Fear', love: 'Love', surprise: 'Surprise', neutral: 'Neutral', disgust: 'Disgust' }[String(value).trim().toLowerCase()] || String(value))
export const confidencePercent = value => {
 const bounded = Math.max(0, Math.min(1, Number(value) || 0))
 return `${bounded >= 0.9995 ? '100.0' : Math.min(99.9, bounded * 100).toFixed(1)}%`
}
export default function ConfidenceBars({ probabilities = {}, id }) {
 const rows = Object.entries(probabilities).sort((a,b)=>b[1]-a[1])
 return <div className="confidence-list" id={id}>{rows.map(([name,value])=><div className="confidence-row" key={name}><span>{emotionLabel(name)}</span><div className="bar-track"><i style={{width:`${Math.max(0,Math.min(1,value))*100}%`}}/></div><b>{confidencePercent(value)}</b></div>)}</div>
}
