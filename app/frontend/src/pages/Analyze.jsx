import { Fragment, useEffect, useMemo, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { ArrowRight, Brain, Image, MessageSquareText, Sparkles } from 'lucide-react'
import { analyze } from '../api'
import { normalizeBunnyMood } from '../bunnyMood'
import Alert from '../components/Alert'
import BunnyGuide from '../components/BunnyGuide'
import ImageInput from '../components/ImageInput'
import ModelSelector from '../components/ModelSelector'
import ResultCard from '../components/ResultCard'
import Scene from '../components/Scene'
import TextInput from '../components/TextInput'
import Webcam from '../components/Webcam'
import { getGuideTips } from '../guide/guideScript'

const SUPPORT_LINE = "It's okay to feel this way. Talking to someone you trust can help."
const prefersReducedMotion = () => window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false

export default function Analyze({ models, supportShown = false, onSupportShown = () => {}, muted = false, onToggleMute = () => {} }) {
  const [modality, setModality] = useState('text')
  const [text, setText] = useState('')
  const [image, setImage] = useState(null)
  const [selected, setSelected] = useState([])
  const [results, setResults] = useState([])
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [guideStage, setGuideStage] = useState('welcome')
  const [guidePhase, setGuidePhase] = useState('idle')
  const [isDirty, setIsDirty] = useState(false)
  const [showBenchmarksTip, setShowBenchmarksTip] = useState(false)
  const [supportLine, setSupportLine] = useState('')
  const [tipIndex, setTipIndex] = useState(0)
  const [wideLayout, setWideLayout] = useState(() => window.matchMedia('(min-width: 901px)').matches)
  const [desktopGuideTarget, setDesktopGuideTarget] = useState(null)
  const [mobileGuideTarget, setMobileGuideTarget] = useState(null)
  const [resultGuideTarget, setResultGuideTarget] = useState(null)
  const supportShownRef = useRef(supportShown)
  const previousModality = useRef(modality)

  useEffect(() => {
    const media = window.matchMedia('(min-width: 901px)')
    const updateLayout = event => setWideLayout(event.matches)
    setWideLayout(media.matches)
    media.addEventListener('change', updateLayout)
    return () => media.removeEventListener('change', updateLayout)
  }, [])

  const available = useMemo(
    () => models.filter(model => model.modality === modality && model.available),
    [models, modality],
  )

  useEffect(() => {
    setSelected(available.length > 1
      ? [available.find(model => model.role === 'proposed')?.name, available.find(model => model.role === 'baseline')?.name].filter(Boolean)
      : available.map(model => model.name))

    if (previousModality.current !== modality) {
      setResults([])
      setError('')
      setIsDirty(true)
      setGuideStage('chooseInput')
      setGuidePhase('idle')
      setShowBenchmarksTip(false)
      setSupportLine('')
    }
    previousModality.current = modality
  }, [modality, available])

  const leadResult = results.find(result => models.find(model => model.name === result.model)?.role === 'proposed') || results[0]
  const activeResult = leadResult && !isDirty ? leadResult : null
  const resultMood = activeResult ? normalizeBunnyMood(activeResult.rule_prediction || activeResult.prediction, modality) : 'neutral'
  const lowConfidence = Boolean(activeResult?.low_confidence)
  const modelRole = activeResult ? models.find(model => model.name === activeResult.model)?.role : 'proposed'
  const currentStage = loading
    ? 'loading'
    : error
      ? 'error'
      : activeResult
        ? showBenchmarksTip ? 'resultBenchmarks' : lowConfidence ? 'lowConfidence' : 'result'
        : guideStage
  const guide = getGuideTips({
    stage: currentStage,
    mood: resultMood,
    lowConfidence: lowConfidence && !showBenchmarksTip,
    mode: modality,
    modelRole,
    errorMessage: error,
  })
  const guideText = guide.tips[Math.min(tipIndex, guide.tips.length - 1)] || ''
  const bunnyMood = loading ? 'thinking' : error ? 'oops' : resultMood
  const bunnyPhase = loading ? 'thinking' : error ? 'guide' : activeResult ? guidePhase : ['chooseInput', 'chooseModel'].includes(guideStage) ? 'guide' : 'idle'

  useEffect(() => {
    if (guidePhase !== 'mirror' || !activeResult) return undefined
    const timer = window.setTimeout(() => setGuidePhase('guide'), 1200)
    return () => window.clearTimeout(timer)
  }, [guidePhase, activeResult])

  useEffect(() => {
    const needsSupport = guidePhase === 'guide'
      && activeResult
      && !lowConfidence
      && activeResult.confidence >= 0.8
      && ['sad', 'fear', 'angry'].includes(resultMood)

    if (!needsSupport) {
      setSupportLine('')
      return
    }
    if (!supportShown && !supportShownRef.current) {
      supportShownRef.current = true
      onSupportShown()
      setSupportLine(SUPPORT_LINE)
    }
  }, [guidePhase, activeResult, lowConfidence, resultMood, supportShown, onSupportShown])

  function markReady(stage = 'ready') {
    setError('')
    setIsDirty(true)
    setGuideStage(stage)
    setGuidePhase('idle')
    setShowBenchmarksTip(false)
    setSupportLine('')
    setTipIndex(0)
  }

  function chooseFile(file) {
    if (file && (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type) || file.size > 8 * 1024 * 1024)) {
      setError('Choose a JPG, PNG, or WebP image under 8 MB.')
      setGuideStage('error')
      setGuidePhase('guide')
      setIsDirty(true)
      return
    }
    setImage(file)
    markReady()
  }

  async function submit(event) {
    event.preventDefault()
    setError('')
    setResults([])
    setSupportLine('')
    setShowBenchmarksTip(false)
    setIsDirty(false)

    if (modality === 'text' && !text.trim()) {
      setError('Please type some text before analyzing.')
      setGuideStage('error')
      setGuidePhase('guide')
      return
    }
    if (modality === 'face' && !image) {
      setError('Please upload an image or capture one with your camera.')
      setGuideStage('error')
      setGuidePhase('guide')
      return
    }
    if (!selected.length) {
      setError('There are no available models for this input yet.')
      setGuideStage('error')
      setGuidePhase('guide')
      return
    }

    setLoading(true)
    setGuideStage('loading')
    setGuidePhase('idle')
    try {
      const data = await analyze({ modality, text, image, models: selected })
      setResults(data.results)
      setGuideStage('result')
      setGuidePhase(prefersReducedMotion() ? 'guide' : 'mirror')
    } catch (requestError) {
      setError(requestError.message)
      setGuideStage('error')
      setGuidePhase('guide')
    } finally {
      setLoading(false)
    }
  }

  function nextTip() {
    if (currentStage === 'error' || currentStage === 'loading') return
    setTipIndex(index => (index + 1) % Math.max(1, guide.tips.length))
  }

  const guideElement = <Scene mood={bunnyMood}>
    <BunnyGuide
      mood={bunnyMood}
      phase={bunnyPhase}
      confidence={activeResult?.confidence || 0}
      lowConfidence={lowConfidence}
      text={guideText}
      tips={guide.tips}
      tipIndex={tipIndex}
      hasResult={Boolean(activeResult)}
      modality={modality}
      results={results}
      models={models}
      speechVisible={bunnyPhase !== 'mirror'}
      pointAt={bunnyPhase === 'mirror' || activeResult ? null : guide.pointAt}
      muted={muted}
      onNextTip={nextTip}
      onToggleMute={onToggleMute}
    />
  </Scene>
  const guideTarget = activeResult
    ? resultGuideTarget
    : wideLayout ? desktopGuideTarget : mobileGuideTarget

  return (
    <main className="page-wrap">
      <section className="hero">
        <div>
          <div className="hero-kicker"><span className="kicker-dot" /> A little more understanding</div>
          <h1>Emotion, <em>understood.</em></h1>
          <p>Explore the emotional signal in words and expressions, with transparent model insights.</p>
        </div>
        <div className="hero-art">
          <div className="orbit orbit-one" /><div className="orbit orbit-two" />
          <div className="hero-brain"><Brain size={46} /></div>
          <span className="spark spark-a">✳</span><span className="spark spark-b">✦</span>
        </div>
      </section>

      <div className={`analyze-grid ${activeResult ? 'has-result' : ''} ${activeResult && modality === 'face' ? 'face-analysis' : ''}`}>
        <section className="panel input-panel">
          <div className="section-heading">
            <div><span className="eyebrow">01 - INPUT</span><h2>Choose your signal</h2></div>
            <span className="step-badge">Your session stays local</span>
          </div>
          <div className="mode-switch">
            <button type="button" className={modality === 'text' ? 'selected' : ''} onClick={() => setModality('text')}><MessageSquareText size={16} /> Text</button>
            <button type="button" className={modality === 'face' ? 'selected' : ''} onClick={() => setModality('face')}><Image size={16} /> Face image</button>
          </div>

          <form onSubmit={submit}>
            {modality === 'text'
              ? <TextInput value={text} onChange={value => { setText(value); markReady() }} />
              : <><ImageInput file={image} onFile={chooseFile} /><Webcam onCapture={chooseFile} onError={message => { if (!message) { markReady(); return } setError(message); setGuideStage('error'); setGuidePhase('guide'); setIsDirty(true) }} /></>}

            <div className="model-select-area">
              <div className="label-row"><b>Models to compare</b><span>Up to two - same input</span></div>
              <ModelSelector
                models={models}
                modality={modality}
                selected={selected}
                onChange={value => { setSelected(value); markReady('chooseModel') }}
              />
            </div>
            <div className="mobile-guide-slot" ref={setMobileGuideTarget} />
            <Alert tone="error">{error}</Alert>
            <button id="analyze-button" className="button primary submit-button" disabled={loading}>
              {loading ? <span className="spinner" /> : <Sparkles size={16} />}
              {loading ? 'Analyzing...' : 'Analyze emotion'}
              {!loading && <ArrowRight size={16} />}
            </button>
          </form>
        </section>

        <section className="results-area" id="result-card">
          <div className="section-heading">
            <div><span className="eyebrow">02 - INSIGHT</span><h2>Prediction results</h2></div>
            {results.length > 1 && <span className="compare-tag">Side by side</span>}
          </div>
          {results.length
            ? <div className="results-with-guide">
              <div className={`result-grid ${results.length === 1 ? 'single' : ''} ${activeResult ? 'has-guide' : ''}`} id="xai-view">
                {results.map(result => <Fragment key={result.model}>
                  <ResultCard result={result} modality={modality} />
                </Fragment>)}
                {activeResult && <div className="result-guide-slot" ref={setResultGuideTarget} />}
              </div>
            </div>
            : <div className="empty-results"><div className="empty-icon"><Sparkles size={22} /></div><b>Your insights will appear here</b><p>Choose an input and available model, then run an analysis.</p><div className="empty-line" /></div>}
          {!activeResult && <div className="desktop-guide-slot" ref={setDesktopGuideTarget} />}
        </section>
        {guideTarget && createPortal(guideElement, guideTarget)}
      </div>
      <div className="privacy-note"><span>✦</span> For learning and research. Model outputs are estimates, not facts about a person.</div>
    </main>
  )
}
