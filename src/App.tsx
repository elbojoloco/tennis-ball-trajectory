import { useEffect, useMemo, useState } from 'react'

const G = 9.81
const AIR_DENSITY = 1.225
const BALL_MASS = 0.058
const BALL_DIAMETER = 0.067
const BALL_RADIUS = BALL_DIAMETER / 2
const BALL_AREA = Math.PI * BALL_RADIUS ** 2
const DEFAULT_CD = 0.6
const DEFAULT_LIFT_SCALE = 1

const COURT_LENGTH = 23.77
const COURT_WIDTH_DOUBLES = 10.97
const COURT_WIDTH_SINGLES = 8.23
const HALF_COURT = COURT_LENGTH / 2
const NET_X = HALF_COURT
const NET_HEIGHT_CENTER = 0.914
const SERVICE_LINE_FROM_NET = 6.4
const SERVICE_LEFT = HALF_COURT - SERVICE_LINE_FROM_NET
const SERVICE_RIGHT = HALF_COURT + SERVICE_LINE_FROM_NET

type ShotKey = 'A' | 'B'

interface ShotInput {
  label: ShotKey
  speedKmh: number
  angleDeg: number
  spinRpm: number
  contactHeightM: number
  distanceFromNetM: number
  color: string
}

interface PhysicsSettings {
  dragCoefficient: number
  liftScale: number
}

interface PathPoint {
  x: number
  y: number
  t: number
  speed: number
}

type OutcomeKind = 'net' | 'short' | 'in' | 'long' | 'airborne'

interface ShotMetrics {
  landingX?: number
  landingLabel: string
  landingDepthM?: number
  netClearanceM?: number
  peakHeightM: number
  flightTimeS: number
  bounceSpeedKmh?: number
  resultScore: number
}

interface SimResult {
  shot: ShotInput
  points: PathPoint[]
  outcome: OutcomeKind
  metrics: ShotMetrics
  startX: number
  yAtNet?: number
}

const presets = {
  rally: {
    label: 'Rally ball',
    speedKmh: 96,
    angleDeg: 13,
    spinRpm: 1800,
    contactHeightM: 0.78,
    distanceFromNetM: 12.2,
  },
  drive: {
    label: 'Flat drive',
    speedKmh: 122,
    angleDeg: 6.6,
    spinRpm: 600,
    contactHeightM: 0.86,
    distanceFromNetM: 12.7,
  },
  lob: {
    label: 'Safe lob',
    speedKmh: 68,
    angleDeg: 24,
    spinRpm: 900,
    contactHeightM: 0.7,
    distanceFromNetM: 11.4,
  },
  serve: {
    label: 'Second serve',
    speedKmh: 138,
    angleDeg: -1.2,
    spinRpm: 3100,
    contactHeightM: 2.55,
    distanceFromNetM: 11.9,
  },
} as const

const defaultShotA: ShotInput = {
  label: 'A',
  color: '#00a7e1',
  speedKmh: presets.rally.speedKmh,
  angleDeg: presets.rally.angleDeg,
  spinRpm: presets.rally.spinRpm,
  contactHeightM: presets.rally.contactHeightM,
  distanceFromNetM: presets.rally.distanceFromNetM,
}

const defaultShotB: ShotInput = {
  label: 'B',
  color: '#ff7a1a',
  speedKmh: presets.drive.speedKmh,
  angleDeg: presets.drive.angleDeg,
  spinRpm: presets.drive.spinRpm,
  contactHeightM: presets.drive.contactHeightM,
  distanceFromNetM: presets.drive.distanceFromNetM,
}

const kmhToMs = (value: number) => value / 3.6
const msToKmh = (value: number) => value * 3.6
const clamp = (value: number, min: number, max: number) =>
  Math.min(max, Math.max(min, value))
const meters = (value: number) => `${value.toFixed(2)} m`
const signedCm = (value: number) =>
  `${value >= 0 ? '+' : ''}${(value * 100).toFixed(0)} cm`

function useMediaQuery(query: string) {
  const [matches, setMatches] = useState(() =>
    typeof window === 'undefined' ? false : window.matchMedia(query).matches
  )

  useEffect(() => {
    const media = window.matchMedia(query)
    const handleChange = () => setMatches(media.matches)
    handleChange()
    media.addEventListener('change', handleChange)
    return () => media.removeEventListener('change', handleChange)
  }, [query])

  return matches
}

function simulateShot(
  shot: ShotInput,
  physics: PhysicsSettings
): SimResult {
  const startX = NET_X - shot.distanceFromNetM
  const theta = (shot.angleDeg * Math.PI) / 180
  const initialSpeed = kmhToMs(shot.speedKmh)

  let x = startX
  let y = Math.max(BALL_RADIUS, shot.contactHeightM)
  let vx = initialSpeed * Math.cos(theta)
  let vy = initialSpeed * Math.sin(theta)
  let t = 0
  let peakHeightM = y
  let yAtNet: number | undefined
  let netBlocked = false

  const dt = 0.0015
  const maxT = 8
  const dragK =
    (0.5 * AIR_DENSITY * physics.dragCoefficient * BALL_AREA) / BALL_MASS
  const liftK = (0.5 * AIR_DENSITY * physics.liftScale * BALL_AREA) / BALL_MASS
  const omega = (shot.spinRpm * 2 * Math.PI) / 60
  const points: PathPoint[] = [{ x, y, t, speed: initialSpeed }]

  while (t < maxT) {
    const xPrev = x
    const yPrev = y
    const tPrev = t
    const speedPrev = Math.hypot(vx, vy)

    const speed = Math.max(0.01, speedPrev)
    const spinRatio = clamp((omega * BALL_RADIUS) / speed, -0.55, 0.55)
    const liftCoefficient = clamp(1.1 * spinRatio, -0.6, 0.6)

    const axDrag = -dragK * speed * vx
    const ayDrag = -dragK * speed * vy
    const axLift = liftK * speed * speed * liftCoefficient * (vy / speed)
    const ayLift = liftK * speed * speed * liftCoefficient * (-vx / speed)

    vx += (axDrag + axLift) * dt
    vy += (ayDrag + ayLift - G) * dt
    x += vx * dt
    y += vy * dt
    t += dt
    peakHeightM = Math.max(peakHeightM, y)

    if (yAtNet === undefined && xPrev < NET_X && x >= NET_X) {
      const u = (NET_X - xPrev) / Math.max(1e-9, x - xPrev)
      yAtNet = yPrev + u * (y - yPrev)
      netBlocked = yAtNet <= NET_HEIGHT_CENTER + BALL_RADIUS
      if (netBlocked) {
        points.push({
          x: NET_X,
          y: yAtNet,
          t: tPrev + u * (t - tPrev),
          speed: speedPrev,
        })
        break
      }
    }

    if (y <= BALL_RADIUS) {
      const dy = y - yPrev
      const u =
        Math.abs(dy) < 1e-9
          ? 1
          : clamp((BALL_RADIUS - yPrev) / dy, 0, 1)
      const landingX = xPrev + u * (x - xPrev)
      const landingT = tPrev + u * (t - tPrev)
      const bounceSpeed = Math.hypot(vx, vy)
      points.push({
        x: landingX,
        y: BALL_RADIUS,
        t: landingT,
        speed: bounceSpeed,
      })
      break
    }

    if (points.length === 0 || t - points[points.length - 1].t >= 0.012) {
      points.push({ x, y, t, speed: Math.hypot(vx, vy) })
    }

    if (x > COURT_LENGTH + 8 || y > 18) {
      points.push({ x, y, t, speed: Math.hypot(vx, vy) })
      break
    }
  }

  const last = points[points.length - 1]
  const landed = last.y <= BALL_RADIUS + 1e-5
  const landingX = landed ? last.x : undefined
  let outcome: OutcomeKind = 'airborne'

  if (netBlocked) {
    outcome = 'net'
  } else if (landingX !== undefined) {
    if (landingX < NET_X) outcome = 'short'
    else if (landingX > COURT_LENGTH) outcome = 'long'
    else outcome = 'in'
  }

  const landingDepthM =
    landingX === undefined ? undefined : COURT_LENGTH - landingX
  const netClearanceM =
    yAtNet === undefined ? undefined : yAtNet - NET_HEIGHT_CENTER - BALL_RADIUS
  const bounceSpeedKmh = landed ? msToKmh(last.speed) : undefined
  const flightTimeS = last.t
  const resultScore =
    outcome === 'in'
      ? 2
      : outcome === 'long' || outcome === 'short'
        ? 1
        : outcome === 'net'
          ? 0
          : 1

  return {
    shot,
    points,
    outcome,
    startX,
    yAtNet,
    metrics: {
      landingX,
      landingDepthM,
      landingLabel: formatLanding(outcome, landingX),
      netClearanceM,
      peakHeightM,
      flightTimeS,
      bounceSpeedKmh,
      resultScore,
    },
  }
}

function formatLanding(outcome: OutcomeKind, landingX?: number) {
  if (outcome === 'net') return 'stopped by net'
  if (landingX === undefined) return 'still airborne'
  if (outcome === 'short') return `${meters(NET_X - landingX)} before net`
  if (outcome === 'long') return `${meters(landingX - COURT_LENGTH)} long`
  return `${meters(COURT_LENGTH - landingX)} inside baseline`
}

function pathFromPoints(
  points: PathPoint[],
  xScale: (x: number) => number,
  yScale: (y: number) => number
) {
  if (points.length === 0) return ''
  const step = Math.max(1, Math.floor(points.length / 180))
  return points
    .filter((_, index) => index % step === 0 || index === points.length - 1)
    .map((point, index) => {
      const command = index === 0 ? 'M' : 'L'
      return `${command}${xScale(point.x).toFixed(1)} ${yScale(point.y).toFixed(
        1
      )}`
    })
    .join(' ')
}

function outcomeLabel(outcome: OutcomeKind) {
  switch (outcome) {
    case 'in':
      return 'In'
    case 'long':
      return 'Long'
    case 'short':
      return 'Short'
    case 'net':
      return 'Net'
    case 'airborne':
      return 'Airborne'
  }
}

function outcomeClass(outcome: OutcomeKind) {
  if (outcome === 'in') return 'is-good'
  if (outcome === 'net') return 'is-bad'
  return 'is-warn'
}

function statValue(value?: number, suffix = '', digits = 1) {
  if (value === undefined || Number.isNaN(value)) return '-'
  return `${value.toFixed(digits)}${suffix}`
}

function ShotSlider({
  label,
  value,
  min,
  max,
  step,
  unit,
  onChange,
}: {
  label: string
  value: number
  min: number
  max: number
  step: number
  unit: string
  onChange: (value: number) => void
}) {
  return (
    <label className="slider-control">
      <span className="slider-label">
        <span>{label}</span>
        <strong>
          {value.toFixed(step < 1 ? 1 : 0)}
          {unit}
        </strong>
      </span>
      <input
        min={min}
        max={max}
        onChange={event => onChange(Number(event.target.value))}
        step={step}
        type="range"
        value={value}
      />
    </label>
  )
}

function ShotEditor({
  shot,
  result,
  onChange,
  onPreset,
}: {
  shot: ShotInput
  result: SimResult
  onChange: (shot: ShotInput) => void
  onPreset: (key: keyof typeof presets) => void
}) {
  const set = (patch: Partial<ShotInput>) => onChange({ ...shot, ...patch })

  return (
    <section className="shot-editor">
      <header className="shot-editor-header">
        <div>
          <span className="eyebrow">Trajectory {shot.label}</span>
          <h2 style={{ color: shot.color }}>{outcomeLabel(result.outcome)}</h2>
        </div>
        <span className={`result-pill ${outcomeClass(result.outcome)}`}>
          {result.metrics.landingLabel}
        </span>
      </header>

      <div className="preset-row" aria-label={`Presets for shot ${shot.label}`}>
        {(Object.keys(presets) as Array<keyof typeof presets>).map(key => (
          <button key={key} type="button" onClick={() => onPreset(key)}>
            {presets[key].label}
          </button>
        ))}
      </div>

      <div className="sliders">
        <ShotSlider
          label="Speed"
          max={180}
          min={35}
          onChange={speedKmh => set({ speedKmh })}
          step={1}
          unit=" km/h"
          value={shot.speedKmh}
        />
        <ShotSlider
          label="Launch angle"
          max={30}
          min={-5}
          onChange={angleDeg => set({ angleDeg })}
          step={0.1}
          unit=" deg"
          value={shot.angleDeg}
        />
        <ShotSlider
          label="Spin"
          max={5200}
          min={-2200}
          onChange={spinRpm => set({ spinRpm })}
          step={50}
          unit=" rpm"
          value={shot.spinRpm}
        />
        <ShotSlider
          label="Contact height"
          max={2.9}
          min={0.35}
          onChange={contactHeightM => set({ contactHeightM })}
          step={0.01}
          unit=" m"
          value={shot.contactHeightM}
        />
        <ShotSlider
          label="Distance from net"
          max={16}
          min={5.5}
          onChange={distanceFromNetM => set({ distanceFromNetM })}
          step={0.1}
          unit=" m"
          value={shot.distanceFromNetM}
        />
      </div>
    </section>
  )
}

function SummaryCard({ result }: { result: SimResult }) {
  const clearance = result.metrics.netClearanceM
  const depth = result.metrics.landingDepthM

  return (
    <article className="summary-card" style={{ borderColor: result.shot.color }}>
      <div className="summary-topline">
        <span style={{ background: result.shot.color }}>{result.shot.label}</span>
        <strong>{outcomeLabel(result.outcome)}</strong>
      </div>
      <dl>
        <div>
          <dt>Net clearance</dt>
          <dd>{clearance === undefined ? '-' : signedCm(clearance)}</dd>
        </div>
        <div>
          <dt>Landing</dt>
          <dd>{result.metrics.landingLabel}</dd>
        </div>
        <div>
          <dt>Peak</dt>
          <dd>{statValue(result.metrics.peakHeightM, ' m')}</dd>
        </div>
        <div>
          <dt>Time</dt>
          <dd>{statValue(result.metrics.flightTimeS, ' s', 2)}</dd>
        </div>
        <div>
          <dt>Bounce speed</dt>
          <dd>{statValue(result.metrics.bounceSpeedKmh, ' km/h', 0)}</dd>
        </div>
        <div>
          <dt>Depth</dt>
          <dd>{depth === undefined ? '-' : meters(Math.abs(depth))}</dd>
        </div>
      </dl>
    </article>
  )
}

function TrajectoryScene({ results }: { results: SimResult[] }) {
  const compact = useMediaQuery('(max-width: 640px)')
  const allPoints = results.flatMap(result => result.points)
  const minX =
    Math.min(
      -1.2,
      ...results.map(result => result.startX),
      ...allPoints.map(point => point.x)
    ) - 0.8
  const maxX =
    Math.max(
      COURT_LENGTH + 2.6,
      ...allPoints.map(point => point.x),
      ...results.map(result => result.startX)
    ) + 0.8
  const maxY =
    Math.max(4.2, ...allPoints.map(point => point.y), NET_HEIGHT_CENTER) + 0.8

  const width = compact ? 760 : 1000
  const height = compact ? 520 : 430
  const left = compact ? 44 : 58
  const right = compact ? 24 : 32
  const top = compact ? 30 : 34
  const bottom = compact ? 58 : 64
  const plotW = width - left - right
  const plotH = height - top - bottom
  const xScale = (x: number) => left + ((x - minX) / (maxX - minX)) * plotW
  const yScale = (y: number) => top + (1 - y / maxY) * plotH
  const groundY = yScale(0)
  const yTicks = Array.from({ length: Math.floor(maxY) + 1 }, (_, i) => i)

  return (
    <section className="visual-panel">
      <div className="visual-copy">
        <span className="eyebrow">True scale side profile</span>
        <h2>How the shot actually travels</h2>
      </div>
      <svg
        aria-label="Side view tennis trajectory"
        className="trajectory-svg"
        role="img"
        viewBox={`0 0 ${width} ${height}`}
      >
        <defs>
          <linearGradient id="sky" x1="0" x2="0" y1="0" y2="1">
            <stop offset="0%" stopColor="#e9f7ff" />
            <stop offset="55%" stopColor="#f7fbef" />
            <stop offset="100%" stopColor="#d7f0bd" />
          </linearGradient>
          <linearGradient id="courtSide" x1="0" x2="1" y1="0" y2="0">
            <stop offset="0%" stopColor="#4c9b57" />
            <stop offset="50%" stopColor="#68ad55" />
            <stop offset="100%" stopColor="#4c9b57" />
          </linearGradient>
          <filter id="softShadow" height="150%" width="150%" x="-25%" y="-25%">
            <feDropShadow
              dx="0"
              dy="7"
              floodColor="#204421"
              floodOpacity="0.22"
              stdDeviation="5"
            />
          </filter>
        </defs>

        <rect fill="url(#sky)" height={height} rx="26" width={width} />
        <rect
          fill="rgba(255,255,255,0.42)"
          height={plotH}
          width={plotW}
          x={left}
          y={top}
        />

        {yTicks.map(tick => (
          <g key={tick}>
            <line
              className="grid-line"
              x1={left}
              x2={left + plotW}
              y1={yScale(tick)}
              y2={yScale(tick)}
            />
            <text className="axis-label" x={left - 12} y={yScale(tick) + 4}>
              {tick}m
            </text>
          </g>
        ))}

        <rect
          fill="url(#courtSide)"
          height="20"
          rx="8"
          width={xScale(COURT_LENGTH) - xScale(0)}
          x={xScale(0)}
          y={groundY - 8}
        />
        <line
          className="ground-line"
          x1={xScale(minX)}
          x2={xScale(maxX)}
          y1={groundY}
          y2={groundY}
        />
        <line
          className="court-line"
          x1={xScale(0)}
          x2={xScale(0)}
          y1={groundY - 24}
          y2={groundY + 12}
        />
        <line
          className="court-line"
          x1={xScale(COURT_LENGTH)}
          x2={xScale(COURT_LENGTH)}
          y1={groundY - 24}
          y2={groundY + 12}
        />
        <line
          className="service-marker"
          x1={xScale(SERVICE_LEFT)}
          x2={xScale(SERVICE_LEFT)}
          y1={groundY - 18}
          y2={groundY + 8}
        />
        <line
          className="service-marker"
          x1={xScale(SERVICE_RIGHT)}
          x2={xScale(SERVICE_RIGHT)}
          y1={groundY - 18}
          y2={groundY + 8}
        />
        <g filter="url(#softShadow)">
          <line
            className="net-post"
            x1={xScale(NET_X)}
            x2={xScale(NET_X)}
            y1={groundY}
            y2={yScale(NET_HEIGHT_CENTER)}
          />
          <rect
            className="net-band"
            height="5"
            rx="2.5"
            width="34"
            x={xScale(NET_X) - 17}
            y={yScale(NET_HEIGHT_CENTER)}
          />
        </g>

        <text className="court-caption" x={xScale(0)} y={groundY + 40}>
          near baseline
        </text>
        <text className="court-caption" x={xScale(NET_X)} y={groundY + 40}>
          net
        </text>
        <text className="court-caption" x={xScale(COURT_LENGTH)} y={groundY + 40}>
          far baseline
        </text>

        {results.map(result => {
          const last = result.points[result.points.length - 1]
          const path = pathFromPoints(result.points, xScale, yScale)
          const clearance = result.metrics.netClearanceM

          return (
            <g key={result.shot.label}>
              <path
                d={path}
                fill="none"
                stroke={result.shot.color}
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth="5"
              />
              <path
                d={path}
                fill="none"
                opacity="0.22"
                stroke={result.shot.color}
                strokeLinecap="round"
                strokeWidth="15"
              />
              <circle
                cx={xScale(result.startX)}
                cy={yScale(result.shot.contactHeightM)}
                fill={result.shot.color}
                r="8"
              />
              <circle
                cx={xScale(last.x)}
                cy={yScale(last.y)}
                fill="#fff9c4"
                r="8"
                stroke={result.shot.color}
                strokeWidth="4"
              />
              {clearance !== undefined && (
                <text
                  className="clearance-label"
                  fill={result.shot.color}
                  x={xScale(NET_X) + 12}
                  y={yScale(NET_HEIGHT_CENTER) - (result.shot.label === 'A' ? 30 : 10)}
                >
                  {result.shot.label} {signedCm(clearance)}
                </text>
              )}
            </g>
          )
        })}
      </svg>
    </section>
  )
}

function TopDownCourt({ results }: { results: SimResult[] }) {
  const width = 1080
  const height = 560
  const courtX = 40
  const courtY = 49
  const courtW = 1000
  const courtH = (COURT_WIDTH_DOUBLES / COURT_LENGTH) * courtW
  const centerY = courtY + courtH / 2
  const xScale = (x: number) => courtX + (x / COURT_LENGTH) * courtW
  const yForShot = (label: ShotKey) => centerY + (label === 'A' ? -34 : 34)
  const singlesInset =
    ((COURT_WIDTH_DOUBLES - COURT_WIDTH_SINGLES) / 2 / COURT_WIDTH_DOUBLES) *
    courtH

  return (
    <section className="mini-court-panel">
      <div className="visual-copy">
        <span className="eyebrow">Landing map</span>
        <h2>Depth against a real court</h2>
      </div>
      <svg
        aria-label="Top down tennis court landing map"
        className="court-svg"
        role="img"
        viewBox={`0 0 ${width} ${height}`}
      >
        <defs>
          <linearGradient id="courtTop" x1="0" x2="1" y1="0" y2="1">
            <stop offset="0%" stopColor="#2f8f5b" />
            <stop offset="100%" stopColor="#4fa15f" />
          </linearGradient>
        </defs>
        <rect fill="#eef7e8" height={height} rx="24" width={width} />
        <rect
          fill="url(#courtTop)"
          height={courtH}
          rx="10"
          width={courtW}
          x={courtX}
          y={courtY}
        />
        <rect
          className="court-outline"
          fill="none"
          height={courtH}
          width={courtW}
          x={courtX}
          y={courtY}
        />
        <line
          className="top-court-line"
          x1={xScale(NET_X)}
          x2={xScale(NET_X)}
          y1={courtY}
          y2={courtY + courtH}
        />
        <line
          className="top-court-line"
          x1={xScale(SERVICE_LEFT)}
          x2={xScale(SERVICE_LEFT)}
          y1={courtY + singlesInset}
          y2={courtY + courtH - singlesInset}
        />
        <line
          className="top-court-line"
          x1={xScale(SERVICE_RIGHT)}
          x2={xScale(SERVICE_RIGHT)}
          y1={courtY + singlesInset}
          y2={courtY + courtH - singlesInset}
        />
        <line
          className="top-court-line"
          x1={courtX}
          x2={courtX + courtW}
          y1={courtY + singlesInset}
          y2={courtY + singlesInset}
        />
        <line
          className="top-court-line"
          x1={courtX}
          x2={courtX + courtW}
          y1={courtY + courtH - singlesInset}
          y2={courtY + courtH - singlesInset}
        />
        <line
          className="top-court-line"
          x1={xScale(SERVICE_LEFT)}
          x2={xScale(SERVICE_RIGHT)}
          y1={centerY}
          y2={centerY}
        />
        {results.map(result => {
          const landingX = clamp(
            result.metrics.landingX ?? COURT_LENGTH,
            0,
            COURT_LENGTH
          )
          const markerX = xScale(landingX)
          const markerY = yForShot(result.shot.label)
          const startX = clamp(result.startX, 0, COURT_LENGTH)

          return (
            <g key={result.shot.label}>
              <line
                stroke={result.shot.color}
                strokeDasharray="10 10"
                strokeLinecap="round"
                strokeWidth="5"
                x1={xScale(startX)}
                x2={markerX}
                y1={markerY}
                y2={markerY}
              />
              <circle
                cx={markerX}
                cy={markerY}
                fill="#fff9c4"
                r="17"
                stroke={result.shot.color}
                strokeWidth="6"
              />
              <text
                className="top-marker-label"
                fill={result.shot.color}
                x={markerX}
                y={markerY + 5}
              >
                {result.shot.label}
              </text>
              {result.outcome === 'long' && (
                <path
                  d={`M ${xScale(COURT_LENGTH) + 18} ${markerY - 20} L ${
                    xScale(COURT_LENGTH) + 48
                  } ${markerY} L ${xScale(COURT_LENGTH) + 18} ${markerY + 20}`}
                  fill="none"
                  stroke={result.shot.color}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth="5"
                />
              )}
            </g>
          )
        })}
        <text className="court-note" x={courtX} y={courtY + courtH + 42}>
          Doubles court outline, singles lines, service boxes, net, and baseline
          depths are scaled from official dimensions.
        </text>
      </svg>
    </section>
  )
}

export default function App() {
  const [shotA, setShotA] = useState(defaultShotA)
  const [shotB, setShotB] = useState(defaultShotB)
  const [physics, setPhysics] = useState<PhysicsSettings>({
    dragCoefficient: DEFAULT_CD,
    liftScale: DEFAULT_LIFT_SCALE,
  })
  const [showPhysics, setShowPhysics] = useState(false)

  const resultA = useMemo(() => simulateShot(shotA, physics), [shotA, physics])
  const resultB = useMemo(() => simulateShot(shotB, physics), [shotB, physics])
  const results = [resultA, resultB]
  const bestResult = [...results].sort(
    (a, b) => b.metrics.resultScore - a.metrics.resultScore
  )[0]

  const applyPreset = (target: ShotKey, key: keyof typeof presets) => {
    const preset = presets[key]
    const patch = {
      speedKmh: preset.speedKmh,
      angleDeg: preset.angleDeg,
      spinRpm: preset.spinRpm,
      contactHeightM: preset.contactHeightM,
      distanceFromNetM: preset.distanceFromNetM,
    }

    if (target === 'A') setShotA(shot => ({ ...shot, ...patch }))
    else setShotB(shot => ({ ...shot, ...patch }))
  }

  const reset = () => {
    setShotA(defaultShotA)
    setShotB(defaultShotB)
    setPhysics({ dragCoefficient: DEFAULT_CD, liftScale: DEFAULT_LIFT_SCALE })
  }

  return (
    <main className="app-shell">
      <section className="hero">
        <div className="hero-copy">
          <span className="eyebrow">Tennis trajectory calculator</span>
          <h1>Shape a shot that clears the net and lands with purpose.</h1>
          <p>
            Compare speed, launch angle, contact height, drag, and topspin with
            a proportional court view and a physics model that includes
            quadratic air drag plus spin lift.
          </p>
        </div>
        <div className="hero-actions">
          <button type="button" onClick={reset}>
            Reset
          </button>
          <button
            className="secondary"
            type="button"
            onClick={() =>
              setShotB({
                ...shotA,
                label: 'B',
                color: defaultShotB.color,
                spinRpm: shotA.spinRpm + 1300,
              })
            }
          >
            Compare more topspin
          </button>
        </div>
      </section>

      <section className="score-strip">
        <div>
          <span className="eyebrow">Current read</span>
          <strong>
            Shot {bestResult.shot.label} is the cleaner shape right now
          </strong>
        </div>
        <p>
          The model checks ball-center net clearance, exact first bounce, peak
          height, time aloft, and estimated bounce speed.
        </p>
      </section>

      <TrajectoryScene results={results} />

      <section className="summary-grid">
        <SummaryCard result={resultA} />
        <SummaryCard result={resultB} />
      </section>

      <section className="workspace-grid">
        <ShotEditor
          onChange={setShotA}
          onPreset={key => applyPreset('A', key)}
          result={resultA}
          shot={shotA}
        />
        <ShotEditor
          onChange={setShotB}
          onPreset={key => applyPreset('B', key)}
          result={resultB}
          shot={shotB}
        />
      </section>

      <TopDownCourt results={results} />

      <section className="physics-panel">
        <button
          aria-expanded={showPhysics}
          className="physics-toggle"
          type="button"
          onClick={() => setShowPhysics(value => !value)}
        >
          {showPhysics ? 'Hide' : 'Tune'} physics constants
        </button>
        {showPhysics && (
          <div className="physics-controls">
            <ShotSlider
              label="Drag coefficient"
              max={0.95}
              min={0.35}
              onChange={dragCoefficient =>
                setPhysics(settings => ({ ...settings, dragCoefficient }))
              }
              step={0.01}
              unit=""
              value={physics.dragCoefficient}
            />
            <ShotSlider
              label="Spin lift scale"
              max={1.6}
              min={0}
              onChange={liftScale =>
                setPhysics(settings => ({ ...settings, liftScale }))
              }
              step={0.01}
              unit=""
              value={physics.liftScale}
            />
            <p>
              Drag uses 0.5 * rho * Cd * area * v^2. Spin uses a lift
              coefficient derived from spin ratio, with positive rpm treated as
              topspin and therefore a downward curve.
            </p>
          </div>
        )}
      </section>
    </main>
  )
}
