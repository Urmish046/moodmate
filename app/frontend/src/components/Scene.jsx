import { useEffect, useRef, useState } from 'react'

const stars = [
  [76, 66, 8, 'sparkle'], [144, 185, 5, 'dot'], [218, 89, 6, 'sparkle'], [286, 150, 4, 'dot'],
  [366, 58, 5, 'sparkle'], [438, 116, 7, 'sparkle'], [512, 73, 4, 'dot'], [586, 126, 6, 'sparkle'],
  [632, 63, 4, 'dot'], [762, 143, 5, 'sparkle'], [713, 211, 4, 'dot'], [86, 250, 4, 'sparkle'],
]

const fireflies = [
  [132, 302], [184, 341], [234, 292], [286, 324], [322, 358], [366, 283],
  [408, 306], [448, 338], [476, 350], [528, 318], [564, 294], [624, 342], [706, 307], [756, 364],
]

function Star({ x, y, size, kind, index }) {
  return <g className={`scene-star scene-star-${kind} scene-animated`} transform={`translate(${x} ${y})`} style={{ '--scene-delay': `${index * 170}ms`, '--scene-star-size': size }}>
    {kind === 'sparkle'
      ? <path d={`M0 ${-size} Q${size * .16} ${-size * .16} ${size} 0 Q${size * .16} ${size * .16} 0 ${size} Q${-size * .16} ${size * .16} ${-size} 0 Q${-size * .16} ${-size * .16} 0 ${-size}Z`} />
      : <circle r={size * .55} />}
  </g>
}

function Cloud({ className, x, y }) {
  return <g transform={`translate(${x} ${y})`}>
    <g className={`scene-cloud ${className} scene-animated`}>
      <path d="M5 28c0-9 8-15 18-14 4-12 21-15 29-5 11-4 23 4 22 15 9 1 13 7 12 14H13C7 38 5 34 5 28Z" />
      <path className="scene-cloud-shine" d="M19 20c5-9 16-11 22-5m18 1c6 0 11 4 12 9" />
    </g>
  </g>
}

function Flower({ x, y, color, delay = 0, droop = false }) {
  return <g transform={`translate(${x} ${y})`}>
    <g className={`scene-flower scene-animated ${droop ? 'scene-flower-droop' : ''}`} style={{ '--scene-delay': `${delay}ms` }}>
      <path className="scene-flower-stem" d="M0 18q-2-10 1-17m0 10q-7-7-10-5m10 9q6-7 10-5" />
      <g transform="translate(1 0)">
        <ellipse fill={color} cy="-7" rx="3" ry="5" /><ellipse fill={color} cy="7" rx="3" ry="5" />
        <ellipse fill={color} cx="-7" rx="5" ry="3" /><ellipse fill={color} cx="7" rx="5" ry="3" />
        <ellipse fill={color} cx="-5" cy="-5" rx="3" ry="4" transform="rotate(-42 -5 -5)" />
        <ellipse fill={color} cx="5" cy="-5" rx="3" ry="4" transform="rotate(42 5 -5)" />
        <ellipse fill={color} cx="-5" cy="5" rx="3" ry="4" transform="rotate(42 -5 5)" />
        <ellipse fill={color} cx="5" cy="5" rx="3" ry="4" transform="rotate(-42 5 5)" />
        <circle className="scene-flower-center" r="3.2" />
      </g>
    </g>
  </g>
}

function Sprig({ x, y, flip = false, delay = 0 }) {
  return <g className="scene-sprig scene-animated" transform={`translate(${x} ${y}) scale(${flip ? -1 : 1} 1)`} style={{ '--scene-delay': `${delay}ms` }}>
    <path className="scene-sprig-stem" d="M0 40Q-2 20 5 0" />
    <path className="scene-sprig-leaf" d="M1 31C-16 28-19 17-12 12-1 13 7 21 1 31Z" />
    <path className="scene-sprig-leaf scene-sprig-leaf-light" d="M3 22C15 17 17 8 12 4 3 7 0 14 3 22Z" />
    <path className="scene-sprig-leaf" d="M4 12C-7 8-8 1-3-3 4 0 7 6 4 12Z" />
  </g>
}

function Mushroom({ x, y, scale = 1 }) {
  return <g transform={`translate(${x} ${y}) scale(${scale})`}>
    <path className="scene-mushroom-stem" d="M-5 0q1-12 2-19h8q2 10 4 19Z" />
    <path className="scene-mushroom-cap" d="M-18-18c2-19 31-24 39-4q3 7-2 10h-34q-5 0-3-6Z" />
    <circle className="scene-mushroom-dot" cx="-7" cy="-23" r="3" /><circle className="scene-mushroom-dot" cx="7" cy="-19" r="2.4" />
    <circle className="scene-mushroom-dot" cx="17" cy="-14" r="2" />
  </g>
}

function Scene({ mood = 'neutral', children }) {
  const sceneRef = useRef(null)
  const [active, setActive] = useState(false)

  useEffect(() => {
    const node = sceneRef.current
    if (!node) return undefined
    let intersecting = false
    const update = () => setActive(intersecting && !document.hidden)
    const onVisibility = () => update()
    document.addEventListener('visibilitychange', onVisibility)
    if (typeof IntersectionObserver === 'undefined') {
      intersecting = true
      update()
      return () => document.removeEventListener('visibilitychange', onVisibility)
    }
    const observer = new IntersectionObserver(([entry]) => {
      intersecting = entry.isIntersecting
      update()
    }, { rootMargin: '80px', threshold: 0 })
    observer.observe(node)
    return () => {
      observer.disconnect()
      document.removeEventListener('visibilitychange', onVisibility)
    }
  }, [])

  return (
    <div ref={sceneRef} className={`scene scene-mood-${mood} ${active ? 'scene-active' : ''}`} aria-label="Mochi's dreamy meadow guide scene">
      <div className="scene-sky-glow" />
      <div className="scene-mood-wash" />
      <svg className="scene-art" viewBox="0 0 800 500" preserveAspectRatio="xMidYMax meet" aria-hidden="true">
        <defs>
          <radialGradient id="scene-halo-gradient">
            <stop offset="0%" stopColor="var(--pink-300)" stopOpacity=".46" />
            <stop offset="48%" stopColor="var(--lav-300)" stopOpacity=".22" />
            <stop offset="100%" stopColor="var(--lav-100)" stopOpacity="0" />
          </radialGradient>
          <linearGradient id="scene-hill-fade" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stopColor="var(--scene-mask-opaque)" stopOpacity="0" />
            <stop offset="12%" stopColor="var(--scene-mask-opaque)" stopOpacity=".75" />
            <stop offset="25%" stopColor="var(--scene-mask-opaque)" />
            <stop offset="75%" stopColor="var(--scene-mask-opaque)" />
            <stop offset="90%" stopColor="var(--scene-mask-opaque)" stopOpacity=".75" />
            <stop offset="100%" stopColor="var(--scene-mask-opaque)" stopOpacity="0" />
          </linearGradient>
          <mask id="scene-hill-mask"><rect width="800" height="500" fill="url(#scene-hill-fade)" /></mask>
          <linearGradient id="scene-hill-back" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="var(--scene-mint)" /><stop offset="100%" stopColor="var(--scene-lilac-grass)" />
          </linearGradient>
          <linearGradient id="scene-hill-front" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="var(--scene-soft-green)" /><stop offset="100%" stopColor="var(--scene-deep-grass)" />
          </linearGradient>
          <filter id="scene-lantern-glow" x="-180%" y="-180%" width="460%" height="460%"><feGaussianBlur stdDeviation="8" /></filter>
        </defs>

        <ellipse className="scene-halo" cx="285" cy="278" rx="245" ry="205" fill="url(#scene-halo-gradient)" />

        <g className="scene-moon scene-animated" transform="translate(692 67)">
          <circle className="scene-moon-halo" r="47" />
          <path className="scene-moon-body" d="M18-36A39 39 0 1 0 33 30 34 34 0 0 1 18-36Z" />
          <path className="scene-moon-face" d="M-1-4q5 6 10 0m10-1q5 6 10 0m-16 14q6 5 12 0" />
          <path className="scene-moon-tear" d="M8 3q-5 7 0 10 5-2 0-10Z" />
          <text className="scene-moon-exclaim" x="43" y="-24">!</text>
        </g>

        {stars.map(([x, y, size, kind], index) => <Star key={`star-${index}`} x={x} y={y} size={size} kind={kind} index={index} />)}

        <Cloud className="scene-cloud-one" x={68} y={129} />
        <Cloud className="scene-cloud-two" x={320} y={94} />
        <Cloud className="scene-cloud-three" x={518} y={162} />

        <g className="scene-rain">
          {[0, 1, 2, 3, 4].map((index) => <path key={`rain-${index}`} className="scene-rain-drop scene-animated" d="M0-5C-1-2-4 1-4 3a4 4 0 0 0 8 0c0-2-3-5-4-8Z" transform={`translate(${252 + index * 24} ${222 + (index % 2) * 15})`} style={{ '--scene-delay': `${index * 230}ms` }} />)}
        </g>

        <g className="scene-hearts">
          {[0, 1, 2].map((index) => <path key={`heart-${index}`} className="scene-heart scene-animated" d="M0 3c-16-10-7-21 0-12 7-9 16 2 0 12Z" transform={`translate(${185 + index * 42} ${330 + (index % 2) * 20})`} style={{ '--scene-delay': `${index * 500}ms` }} />)}
        </g>

        <g className="scene-angry-puffs">
          <circle className="scene-angry-puff scene-animated" cx="138" cy="364" r="7" />
          <circle className="scene-angry-puff scene-animated" cx="153" cy="348" r="4" />
          <circle className="scene-angry-puff scene-animated" cx="674" cy="365" r="6" />
        </g>

        <g mask="url(#scene-hill-mask)">
          <path d="M-15 395C73 346 152 352 222 382c61-29 133-30 205 2 80-47 160-43 240-4 58-27 106-23 151 1v145H-15Z" fill="url(#scene-hill-back)" />
          <path d="M-10 431c92-48 156-40 243-12 82-33 152-19 228 7 93-40 176-35 264-1 44-20 70-17 91-8v91H-10Z" fill="url(#scene-hill-front)" />

        <g className="scene-grass-group">
            {[[110, 414], [193, 414], [286, 421], [352, 420], [448, 420], [514, 418], [614, 414], [700, 418]].map(([x, y], index) => <g key={`grass-${index}`} transform={`translate(${x} ${y})`}>
              <g className="scene-grass scene-animated" style={{ '--scene-delay': `${index * 120}ms` }}>
                <path d="M0 0q-8-17-4-25m5 25q2-19 11-28m-10 28q-1-12-14-18" />
              </g>
            </g>)}
          </g>

          <Sprig x={328} y={411} delay={160} />
          <Sprig x={470} y={411} flip delay={430} />

          <Mushroom x={69} y={405} scale={.8} /><Mushroom x={736} y={410} scale={.66} /><Mushroom x={586} y={429} scale={.48} />

          <g className="scene-carrots" transform="translate(653 409)">
            <path className="scene-carrot-leaf scene-animated" d="M0 3q-12-16-19-12m18 11q0-18 9-22m-8 21q10-13 19-12" />
            <path className="scene-carrot" d="M-5 4 5 4 0 28Z" /><path className="scene-carrot-leaf scene-animated" d="M17 2q-8-12-14-10m15 10q3-15 10-17" transform="translate(12 0)" />
            <path className="scene-carrot" d="M16 5 25 5 21 27Z" />
          </g>

          <g className="scene-clover scene-animated" transform="translate(125 430)">
            <path className="scene-flower-stem" d="M0 10V-9" />
            <circle cx="-5" cy="-11" r="5" /><circle cx="5" cy="-11" r="5" /><circle cx="0" cy="-16" r="5" /><circle className="scene-clover-center" cy="-11" r="2" />
          </g>

          <Flower x={95} y={397} color="var(--white)" delay={120} />
          <Flower x={245} y={424} color="var(--scene-flower-yellow)" delay={380} />
          <Flower x={310} y={416} color="var(--pink-300)" delay={250} />
          <Flower x={367} y={430} color="var(--white)" delay={720} />
          <Flower x={432} y={427} color="var(--scene-flower-yellow)" delay={510} />
          <Flower x={493} y={414} color="var(--pink-300)" delay={930} />
          <Flower x={552} y={415} color="var(--pink-300)" delay={600} />
          <Flower x={714} y={399} color="var(--white)" delay={850} />

          <g className="scene-lantern" transform="translate(767 382)">
            <circle className="scene-lantern-glow" r="22" />
            <path className="scene-lantern-frame" d="M-9-4h18v20h-18Zm-3-4h24v4h-24Zm4-4 4-5h8l4 5" />
            <path className="scene-lantern-light" d="M0 0q-7 7 0 13 7-6 0-13Z" />
          </g>
        </g>

        <g className="scene-butterfly scene-butterfly-one scene-animated" transform="translate(270 315)">
          <path className="scene-butterfly-wing scene-butterfly-wing-left" d="M0 0C-7-15-23-12-19-3-16 4-7 5 0 0Z" />
          <path className="scene-butterfly-wing scene-butterfly-wing-right" d="M0 0C7-15 23-12 19-3 16 4 7 5 0 0Z" />
          <path className="scene-butterfly-body" d="M0-5v14m-1-12-4-3m5 3 4-3" />
        </g>
        <g className="scene-butterfly scene-butterfly-two scene-animated" transform="translate(603 280) scale(.75)">
          <path className="scene-butterfly-wing scene-butterfly-wing-left" d="M0 0C-7-15-23-12-19-3-16 4-7 5 0 0Z" />
          <path className="scene-butterfly-wing scene-butterfly-wing-right" d="M0 0C7-15 23-12 19-3 16 4 7 5 0 0Z" />
          <path className="scene-butterfly-body" d="M0-5v14m-1-12-4-3m5 3 4-3" />
        </g>

        {fireflies.map(([x, y], index) => <circle key={`firefly-${index}`} className="scene-firefly scene-animated" cx={x} cy={y} r={index % 3 === 0 ? 3 : 2.2} style={{ '--scene-delay': `${index * 280}ms`, '--scene-rise': `${16 + (index % 4) * 7}px` }} />)}

        <g className="scene-sparkle-trail">
          {[0, 1, 2, 3, 4].map((index) => <path key={`trail-${index}`} className="scene-trail-sparkle scene-animated" d="M0-5 1.3-1.3 5 0 1.3 1.3 0 5-1.3 1.3-5 0-1.3-1.3Z" transform={`translate(${355 + index * 22} ${405 - index * 10})`} style={{ '--scene-delay': `${index * 380}ms` }} />)}
        </g>
      </svg>
      <div className="scene-content">{children}</div>
    </div>
  )
}

export default Scene
