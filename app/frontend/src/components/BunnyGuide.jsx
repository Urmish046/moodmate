import { useEffect, useRef, useState } from 'react'
import { BUNNY_NAME } from '../guide/config'

const prefersReducedMotion = () => window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false

const particlesFor = mood => {
  if (mood === 'love') return ['♥', '♡', '♥', '♡', '♥', '♡', '♥', '♡', '♥', '♡']
  if (mood === 'happy') return ['✦', '✧', '★', '✦', '✧', '★', '✦', '✧', '★', '✦']
  if (mood === 'sad' || mood === 'fear') return Array(10).fill('drop')
  if (mood === 'angry') return Array(10).fill('steam')
  if (mood === 'surprise') return ['!', '✦', '!', '✧', '!', '✦', '!', '✧', '!', '✦']
  return ['✦', '✧', '✦', '✧', '✦', '✧', '✦', '✧', '✦', '✧']
}

function BunnyIllustration({ mood, phase }) {
  return (
    <svg className={`bunny-illustration expression-${mood} pose-${phase}`} viewBox="0 0 220 230" role="img" aria-label={`${BUNNY_NAME} expressing ${mood}`}>
      <defs>
        <radialGradient id="mochi-fur-volume" cx="32%" cy="20%" r="85%">
          <stop offset="0%" stopColor="color-mix(in srgb, var(--bunny-fur) 42%, white)" />
          <stop offset="58%" stopColor="var(--bunny-fur)" />
          <stop offset="100%" stopColor="color-mix(in srgb, var(--bunny-fur) 70%, var(--bunny-outline))" />
        </radialGradient>
        <radialGradient id="mochi-belly-volume" cx="35%" cy="25%" r="90%">
          <stop offset="0%" stopColor="white" />
          <stop offset="72%" stopColor="var(--bunny-light)" />
          <stop offset="100%" stopColor="color-mix(in srgb, var(--bunny-light) 72%, var(--lav-300))" />
        </radialGradient>
        <radialGradient id="mochi-ear-volume" cx="38%" cy="22%" r="90%">
          <stop offset="0%" stopColor="color-mix(in srgb, var(--bunny-inner) 38%, white)" />
          <stop offset="100%" stopColor="var(--bunny-inner)" />
        </radialGradient>
      </defs>
      <path className="bunny-ear bunny-ear-left" d="M77 107C48 83 38 33 53 17 69 1 91 30 100 91Z" />
      <path className="bunny-ear-inner bunny-ear-inner-left" d="M73 82C58 62 54 33 60 26 69 21 82 49 88 79Z" />
      <path className="bunny-ear bunny-ear-right" d="M126 96c-5-35 8-82 29-84 22-2 27 42 10 78l-17 24Z" />
      <path className="bunny-ear-inner bunny-ear-inner-right" d="M139 78c-2-25 6-49 15-50 10 0 11 27 2 46l-10 16Z" />

      <ellipse className="bunny-body" cx="110" cy="183" rx="48" ry="45" />
      <ellipse className="bunny-belly" cx="110" cy="190" rx="30" ry="27" />
      <ellipse className="bunny-paw bunny-paw-left" cx="81" cy="216" rx="16" ry="9" />
      <ellipse className="bunny-paw bunny-paw-right" cx="139" cy="216" rx="16" ry="9" />
      <path className="bunny-arm bunny-arm-left" d="M73 164c-20 3-25 22-11 32 9 6 20-1 24-13" />
      <path className="bunny-arm bunny-arm-right" d="M147 164c20 3 25 22 11 32-9 6-20-1-24-13" />
      <path className="bunny-cross-arm bunny-cross-arm-back" d="M76 169c14-2 23 15 35 19 12 3 21-13 33-18" />
      <path className="bunny-cross-arm bunny-cross-arm-front" d="M144 174c-13-2-22 13-34 15-12 1-21-12-34-15" />
      <ellipse className="bunny-head" cx="110" cy="119" rx="65" ry="60" />
      <path className="bunny-volume-glint bunny-head-glint" d="M67 105c7-22 26-35 47-37" />
      <path className="bunny-volume-glint bunny-body-glint" d="M83 177c7-12 18-18 31-18" />

      <path className="bunny-brow bunny-brow-left" d="M72 95q14-9 25 0" />
      <path className="bunny-brow bunny-brow-right" d="M123 95q14-9 25 0" />
      <g className="bunny-eyes">
        <ellipse className="bunny-eye" cx="83" cy="116" rx="8" ry="11" />
        <ellipse className="bunny-eye" cx="137" cy="116" rx="8" ry="11" />
        <circle className="bunny-eye-shine" cx="86" cy="112" r="3" />
        <circle className="bunny-eye-shine" cx="140" cy="112" r="3" />
        <path className="bunny-eye-smile" d="M74 117q9 12 18 0M128 117q9 12 18 0" />
        <text className="bunny-heart-eye" x="83" y="122">♥</text>
        <text className="bunny-heart-eye" x="137" y="122">♥</text>
      </g>
      <ellipse className="bunny-cheek bunny-cheek-left" cx="68" cy="142" rx="12" ry="6" />
      <ellipse className="bunny-cheek bunny-cheek-right" cx="152" cy="142" rx="12" ry="6" />
      <path className="bunny-nose" d="M104 132q6-6 12 0l-6 6Z" />
      <path className="bunny-nose-wrinkle bunny-nose-wrinkle-left" d="m99 132-5-3m5 7-6 1" />
      <path className="bunny-nose-wrinkle bunny-nose-wrinkle-right" d="m121 132 5-3m-5 7 6 1" />
      <path className="bunny-mouth" d="M110 138v5m0 0q-8 9-14 0m14 0q8 9 14 0" />
      <path className="bunny-sad-mouth" d="M96 150q14-15 28 0" />
      <path className="bunny-angry-mouth" d="M98 146q12-8 24 0" />
      <path className="bunny-disgust-mouth" d="M96 145q7-5 14 0t14-1" />
      <path className="bunny-joy-mouth" d="M88 139q22 29 44 0-2 22-22 22t-22-22Z" />
      <path className="bunny-joy-tongue" d="M101 154q9 7 18 0" />
      <ellipse className="bunny-open-mouth" cx="110" cy="149" rx="6" ry="8" />
      <path className="bunny-tear" d="M69 126c-1 7-7 10-5 15 2 5 9 4 10-1 1-4-5-8-5-14Z" />
      <path className="bunny-joy-sparkle bunny-joy-sparkle-left" d="m83 105 2.5 7 7 2.5-7 2.5-2.5 7-2.5-7-7-2.5 7-2.5Z" />
      <path className="bunny-joy-sparkle bunny-joy-sparkle-right" d="m137 105 2.5 7 7 2.5-7 2.5-2.5 7-2.5-7-7-2.5 7-2.5Z" />
      <text className="bunny-surprise-mark" x="110" y="47">!</text>
      <path className="bunny-steam" d="M56 130q-9-8 0-15m107 15q9-8 0-15" />
      <path className="bunny-angry-mark" d="M48 83q-8-9 1-17m4 22q-6-10 4-16m112 10q9-9 0-17" />
      <path className="bunny-guide-heart" d="M110 174c-12-11-22 4 0 18 22-14 12-29 0-18Z" />
      <text className="bunny-confused-mark" x="164" y="75">?</text>
      <circle className="bunny-tail" cx="64" cy="193" r="12" />
    </svg>
  )
}

export default function BunnyGuide({
  mood = 'neutral',
  phase = 'idle',
  confidence = 0,
  lowConfidence = false,
  text,
  tips = [],
  tipIndex = 0,
  supportLine = '',
  speechVisible = true,
  pointAt = null,
  muted = false,
  onNextTip,
  onToggleMute,
}) {
  const guideRef = useRef(null)
  const speechScrollRef = useRef(null)
  const [typedText, setTypedText] = useState(() => prefersReducedMotion() ? text || '' : '')

  useEffect(() => {
    if (muted || !pointAt) return undefined
    const target = document.getElementById(pointAt)
    if (!target) return undefined
    target.classList.add('guide-pointed')
    return () => target.classList.remove('guide-pointed')
  }, [muted, pointAt])

  useEffect(() => {
    const guide = guideRef.current
    const stage = guide?.querySelector('.bunny-stage')
    const textarea = document.querySelector('#text-input textarea')
    if (!guide || !stage || !textarea) return undefined

    const updateEyeDirection = () => {
      const bunnyRect = stage.getBoundingClientRect()
      const inputRect = textarea.getBoundingClientRect()
      const dx = inputRect.left + inputRect.width / 2 - (bunnyRect.left + bunnyRect.width / 2)
      const dy = inputRect.top + inputRect.height / 2 - (bunnyRect.top + bunnyRect.height / 2)
      const distance = Math.hypot(dx, dy) || 1
      guide.style.setProperty('--look-x', `${(dx / distance * 2.5).toFixed(2)}px`)
      guide.style.setProperty('--look-y', `${(dy / distance * 2.5).toFixed(2)}px`)
    }

    updateEyeDirection()
    window.addEventListener('resize', updateEyeDirection)
    window.addEventListener('scroll', updateEyeDirection, true)
    const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(updateEyeDirection)
    observer?.observe(stage)
    observer?.observe(textarea)
    return () => {
      window.removeEventListener('resize', updateEyeDirection)
      window.removeEventListener('scroll', updateEyeDirection, true)
      observer?.disconnect()
    }
  }, [])

  useEffect(() => {
    if (muted || !speechVisible || phase === 'thinking' || !text || prefersReducedMotion()) {
      setTypedText(text || '')
      return undefined
    }

    let character = 0
    setTypedText('')
    const timer = window.setInterval(() => {
      character = Math.min(character + 1, text.length)
      setTypedText(text.slice(0, character))
      if (character === text.length) window.clearInterval(timer)
    }, Math.max(8, Math.ceil(900 / Math.max(1, text.length))))

    return () => window.clearInterval(timer)
  }, [muted, phase, speechVisible, text])

  useEffect(() => {
    const scrollArea = speechScrollRef.current
    if (scrollArea) scrollArea.scrollTop = scrollArea.scrollHeight
  }, [typedText, supportLine])

  const intensity = Math.max(0, Math.min(1, confidence || 0))
  const particles = phase === 'mirror' ? particlesFor(mood).slice(0, Math.max(3, Math.ceil(3 + intensity * 7))) : []

  return (
    <aside
      ref={guideRef}
      className={`bunny-guide mood-${mood} phase-${phase} ${lowConfidence ? 'guide-uncertain' : ''} ${muted ? 'guide-muted' : ''} ${pointAt ? `points-to-${pointAt}` : ''}`}
      style={{ '--confidence': intensity, '--aura-scale': 0.88 + intensity * 0.18 }}
      aria-label={`${BUNNY_NAME} emotion guide`}
    >
      <div className="bunny-stage" aria-hidden="true">
        <div className="bunny-aura" />
        <BunnyIllustration mood={mood} phase={phase} />
        {particles.map((particle, index) => {
          const angle = ((index / Math.max(1, particles.length)) * Math.PI * 2) - Math.PI / 2
          const distance = 34 + intensity * 30
          const drop = particle === 'drop'
          const steam = particle === 'steam'
          const mark = drop || steam ? '' : particle
          return (
            <span
              className={`shine-particle ${drop ? 'particle-drop' : ''} ${steam ? 'particle-steam' : ''}`}
              key={`${particle}-${index}`}
              style={{
                '--particle-x': `${Math.cos(angle) * distance}px`,
                '--particle-y': `${Math.sin(angle) * distance}px`,
                '--shine-scale': 0.75 + intensity * 0.9,
                '--shine-delay': `${index * 32}ms`,
              }}
            >{mark}</span>
          )
        })}
      </div>

      <div className="bunny-copy">
        {!muted && <div className={`bunny-speech-wrap ${speechVisible ? 'speech-open' : 'speech-closing'}`} aria-hidden={!speechVisible}>
          {[14, 9, 6].map((size, index) => (
            <span
              className={`bunny-bubble-orb bubble-orb-${index + 1}`}
              key={size}
              style={{ '--bubble-orb-size': `${size}px`, '--bubble-orb-delay': `${520 + (index + 1) * 60}ms`, '--bubble-bob-delay': `${index * 180}ms` }}
              aria-hidden="true"
            />
          ))}
          <svg className="bunny-speech-tail" viewBox="0 0 60 48" aria-hidden="true">
            <defs>
              <linearGradient id="bunny-bubble-fill" x1="0" y1="0" x2="1" y2="1">
                <stop offset="0%" stopColor="var(--white)" />
                <stop offset="100%" stopColor="var(--pink-100)" />
              </linearGradient>
              <linearGradient id="bunny-bubble-outline" x1="0" y1="0" x2="1" y2="1">
                <stop offset="0%" stopColor="var(--pink-300)" />
                <stop offset="48%" stopColor="var(--lav-300)" />
                <stop offset="78%" stopColor="var(--bubble-aqua)" />
                <stop offset="100%" stopColor="var(--pink-300)" />
              </linearGradient>
            </defs>
            <path d="M58 1C49 17 32 21 4 23c24 4 43 12 55 24-8-17-9-32-1-46Z" fill="url(#bunny-bubble-fill)" stroke="url(#bunny-bubble-outline)" strokeWidth="1.6" strokeLinejoin="round" />
          </svg>
          <div className={`bunny-speech ${phase === 'thinking' ? 'bunny-speech-thinking' : ''}`} onClick={() => setTypedText(text || '')}>
            <span className="bunny-speech-gloss" aria-hidden="true" />
            <span className="bunny-speech-sweep" aria-hidden="true" />
            <span className="bunny-speech-sparkle speech-sparkle-one" aria-hidden="true">✦</span>
            <span className="bunny-speech-sparkle speech-sparkle-two" aria-hidden="true">✧</span>
            <div className="bunny-speech-content">
              <span className="bunny-speech-name">{BUNNY_NAME}</span>
              {phase === 'thinking'
                ? <span className="bunny-thinking-dots" aria-hidden="true"><i /><i /><i /></span>
                : <div className="bunny-speech-scroll" ref={speechScrollRef} aria-hidden="true">
                  <p className="bunny-speech-text">{typedText}</p>
                  {tips.length > 1 && <span className="bunny-tip-dots" aria-hidden="true">{tips.map((_, index) => <i className={index === tipIndex ? 'active' : ''} key={index} />)}</span>}
                </div>}
              <span className="sr-only" aria-live="polite" aria-atomic="true">{phase === 'thinking' ? 'Thinking' : text || ''}</span>
            </div>
          </div>
          <span className="bunny-point-cue" aria-hidden="true">↘</span>
        </div>}

        <div className="bunny-controls">
          <button type="button" className="bunny-control" onClick={onNextTip}>Next tip</button>
          <button type="button" className="bunny-control" onClick={onToggleMute} aria-pressed={muted}>
            {muted ? 'Unmute guide' : 'Mute guide'}
          </button>
        </div>
      </div>
    </aside>
  )
}
