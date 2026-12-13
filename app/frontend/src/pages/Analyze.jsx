import { useEffect, useMemo, useState } from 'react'
import { ArrowRight, Brain, Image, MessageSquareText, Sparkles } from 'lucide-react'
import { analyze } from '../api'
import Alert from '../components/Alert'
import ImageInput from '../components/ImageInput'
import ModelSelector from '../components/ModelSelector'
import ResultCard from '../components/ResultCard'
import TextInput from '../components/TextInput'
import Webcam from '../components/Webcam'

export default function Analyze({ models }) {
 const [modality,setModality]=useState('text'),[text,setText]=useState(''),[image,setImage]=useState(null),[selected,setSelected]=useState([]),[results,setResults]=useState([]),[error,setError]=useState(''),[loading,setLoading]=useState(false)
 const available=useMemo(()=>models.filter(m=>m.modality===modality&&m.available),[models,modality])
 useEffect(()=>{setSelected(available.length>1?[available.find(m=>m.role==='proposed')?.name,available.find(m=>m.role==='baseline')?.name].filter(Boolean):available.map(m=>m.name));setResults([]);setError('')},[modality,available])
 function chooseFile(file){setError('');if(file&&(!['image/jpeg','image/png','image/webp'].includes(file.type)||file.size>8*1024*1024)){setError('Choose a JPG, PNG, or WebP image under 8 MB.');return}setImage(file)}
 async function submit(e){e.preventDefault();setError('');setResults([]);if(modality==='text'&&!text.trim()){setError('Please type some text before analyzing.');return}if(modality==='face'&&!image){setError('Please upload an image or capture one with your camera.');return}if(!selected.length){setError('There are no available models for this input yet.');return}setLoading(true);try{const data=await analyze({modality,text,image,models:selected});setResults(data.results)}catch(err){setError(err.message)}finally{setLoading(false)}}
 return <main className="page-wrap"><section className="hero"><div><div className="hero-kicker"><span className="kicker-dot"/> A little more understanding</div><h1>Emotion, <em>understood.</em></h1><p>Explore the emotional signal in words and expressions, with transparent model insights.</p></div><div className="hero-art"><div className="orbit orbit-one"/><div className="orbit orbit-two"/><div className="hero-brain"><Brain size={46}/></div><span className="spark spark-a">✳</span><span className="spark spark-b">✦</span></div></section>
 <div className="analyze-grid"><section className="panel input-panel"><div className="section-heading"><div><span className="eyebrow">01 — INPUT</span><h2>Choose your signal</h2></div><span className="step-badge">Your session stays local</span></div>
 <div className="mode-switch"><button className={modality==='text'?'selected':''} onClick={()=>setModality('text')}><MessageSquareText size={16}/> Text</button><button className={modality==='face'?'selected':''} onClick={()=>setModality('face')}><Image size={16}/> Face image</button></div>
 <form onSubmit={submit}>{modality==='text'?<TextInput value={text} onChange={setText}/>:<><ImageInput file={image} onFile={chooseFile}/><Webcam onCapture={chooseFile}/></>}
 <div className="model-select-area"><div className="label-row"><b>Models to compare</b><span>Up to two · same input</span></div><ModelSelector models={models} modality={modality} selected={selected} onChange={setSelected}/></div>
 <Alert tone="error">{error}</Alert><button className="button primary submit-button" disabled={loading}>{loading?<span className="spinner"/>:<Sparkles size={16}/>} {loading?'Analyzing…':'Analyze emotion'} {!loading&&<ArrowRight size={16}/>}</button>
 </form></section>
 <section className="results-area"><div className="section-heading"><div><span className="eyebrow">02 — INSIGHT</span><h2>Prediction results</h2></div>{results.length>1&&<span className="compare-tag">Side by side</span>}</div>
 {results.length?<div className={`result-grid ${results.length===1?'single':''}`}>{results.map(r=><ResultCard key={r.model} result={r} modality={modality}/>)}</div>:<div className="empty-results"><div className="empty-icon"><Sparkles size={22}/></div><b>Your insights will appear here</b><p>Choose an input and available model, then run an analysis.</p><div className="empty-line"/></div>}
 </section></div><div className="privacy-note"><span>✦</span> For learning and research. Model outputs are estimates, not facts about a person.</div></main>
}
