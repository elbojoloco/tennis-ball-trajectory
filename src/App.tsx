import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'

/**
 * Tennis Ball Trajectory (React + Tailwind + Canvas)
 * --------------------------------------------------
 * Realistic-ish physics: gravity + quadratic air drag + Magnus (spin) force.
 * Compare TWO trajectories (A & B). Court shows baselines, service lines, and net.
 * Detects: into net, short (before net), in, long (beyond baseline). Net clearance shown.
 */

// ---- Physical constants (SI units) ----
const G = 9.81 // m/s^2
const AIR_DENSITY = 1.225 // kg/m^3 (sea level)
const BALL_MASS = 0.058 // kg (tennis ball ~56–59 g)
const BALL_DIAMETER = 0.067 // m (~6.7 cm)
const BALL_RADIUS = BALL_DIAMETER / 2 // m
const BALL_AREA = Math.PI * BALL_RADIUS ** 2 // m^2
const DRAG_COEFF_DEFAULT = 0.6 // Cd ~0.55–0.7 for tennis balls
const MAGNUS_COEFF_DEFAULT = 0.0004 // tuned Magnus factor

// ---- Court dimensions (ITF singles) ----
const COURT_LENGTH = 23.77 // m (baseline to baseline)
const HALF_COURT = COURT_LENGTH / 2 // 11.885 m (baseline to net)
const NET_X = HALF_COURT // m
const NET_HEIGHT_CENTER = 0.914 // m
const SERVICE_LINE_FROM_NET = 6.4 // m
const SERVICE_LINE_LEFT = HALF_COURT - SERVICE_LINE_FROM_NET // 5.485 m from left baseline
const SERVICE_LINE_RIGHT = HALF_COURT + SERVICE_LINE_FROM_NET // 18.285 m from left baseline

// ---- Rendering ----
const PADDING_M = 1.25 // extra meters on each side for nicer view
const CANVAS_MIN_HEIGHT = 420 // px

// ---- Types ----
interface ShotInput {
  speedKmh: number // km/h
  angleDeg: number // degrees above horizontal
  spinRpm: number // + = topspin, - = backspin
  contactHeightM: number // initial height (center of ball)
  distFromNetM: number // horizontal distance from net toward hitter's side
  color: string // stroke/fill color for this shot
  label: string // "A" or "B"
}

interface PhysicsToggles {
  Cd: number
  magnusCoeff: number
}

interface PathPoint {
  x: number
  y: number
  t: number
}

type Outcome =
  | { kind: 'net'; yAtNet: number; clearanceM: number }
  | { kind: 'short'; landingX: number }
  | { kind: 'in'; landingX: number }
  | { kind: 'long'; landingX: number }
  | { kind: 'airlong' }

interface SimResult {
  pts: PathPoint[]
  outcome: Outcome
  peakY: number
  yAtNet?: number
}

// Utility
const kmhToMs = (kmh: number) => kmh / 3.6

// Prefer system dark theme for canvas styling cues
function usePrefersDark() {
  const [dark, setDark] = useState<boolean>(() =>
    typeof window !== 'undefined'
      ? window.matchMedia &&
        window.matchMedia('(prefers-color-scheme: dark)').matches
      : false
  )
  useEffect(() => {
    if (!window.matchMedia) return
    const mq = window.matchMedia('(prefers-color-scheme: dark)')
    const handler = (e: MediaQueryListEvent) => setDark(e.matches)
    mq.addEventListener?.('change', handler)
    return () => mq.removeEventListener?.('change', handler)
  }, [])
  return dark
}

function simulateShot(input: ShotInput, toggles: PhysicsToggles): SimResult {
  const { speedKmh, angleDeg, spinRpm, contactHeightM, distFromNetM } = input
  const v0 = kmhToMs(speedKmh)
  const theta = (angleDeg * Math.PI) / 180

  // Starting position: distance from net on the hitter's side
  let x = NET_X - distFromNetM // can be < 0 (behind baseline) or > 0 (inside court)
  let y = contactHeightM
  let vx = v0 * Math.cos(theta)
  let vy = v0 * Math.sin(theta)

  // Drag constant k where a_drag = -k * v * v_vec
  const k = (0.5 * AIR_DENSITY * toggles.Cd * BALL_AREA) / BALL_MASS

  // Magnus: a_m = C_m * omega * R(90°) * v_vec; +rpm (topspin) pushes DOWN
  const omega = (spinRpm * 2 * Math.PI) / 60 // rad/s
  const Cm = toggles.magnusCoeff

  const dt = 0.0015 // s
  const maxT = 8 // s safety
  const pts: PathPoint[] = []
  let t = 0
  let peakY = y
  let yAtNet: number | undefined = undefined

  while (t < maxT) {
    const v = Math.hypot(vx, vy)

    const axDrag = -k * v * vx
    const ayDrag = -k * v * vy
    const ayGrav = -G

    // R90(vx,vy)=(-vy,vx); invert Y so +omega => downward lift
    const axMagnus = Cm * omega * -vy
    const ayMagnus = Cm * omega * vx * -1

    const ax = axDrag + axMagnus
    const ay = ayDrag + ayGrav + ayMagnus

    const xPrev = x,
      yPrev = y

    // Semi-implicit Euler
    vx += ax * dt
    vy += ay * dt
    x += vx * dt
    y += vy * dt

    t += dt
    peakY = Math.max(peakY, y)

    if (pts.length === 0 || t - pts[pts.length - 1].t > 0.003)
      pts.push({ x, y, t })

    // Interpolate y at net plane when crossing
    if (yAtNet === undefined && xPrev < NET_X && x >= NET_X) {
      const u = (NET_X - xPrev) / (x - xPrev || 1e-9)
      yAtNet = yPrev + u * (y - yPrev)
    }

    // Stop once ball center reaches ground
    if (y <= BALL_RADIUS) break
    if (x > COURT_LENGTH + 6) break // safety if launching too far
  }

  // Outcome
  if (yAtNet !== undefined) {
    const clearance = yAtNet - (NET_HEIGHT_CENTER + BALL_RADIUS)
    if (clearance <= 0) {
      return {
        pts,
        outcome: { kind: 'net', yAtNet, clearanceM: clearance },
        peakY,
        yAtNet,
      }
    }
  }

  const last = pts[pts.length - 1]
  const landed = last && last.y <= BALL_RADIUS + 1e-6
  if (landed) {
    const landingX = last.x
    if (landingX < NET_X)
      return { pts, outcome: { kind: 'short', landingX }, peakY, yAtNet }
    if (landingX > COURT_LENGTH)
      return { pts, outcome: { kind: 'long', landingX }, peakY, yAtNet }
    return { pts, outcome: { kind: 'in', landingX }, peakY, yAtNet }
  }

  return { pts, outcome: { kind: 'airlong' }, peakY, yAtNet }
}

function drawCourt(
  ctx: CanvasRenderingContext2D,
  isDark: boolean,
  _w: number,
  _h: number,
  x2px: (x: number) => number,
  y2px: (y: number) => number
) {
  ctx.save()
  ctx.lineWidth = 2
  ctx.strokeStyle = isDark ? '#cbd5e1' : '#94a3b8' // slate-300 / slate-400

  // Ground line (x-axis)
  ctx.beginPath()
  ctx.moveTo(x2px(-PADDING_M), y2px(0))
  ctx.lineTo(x2px(COURT_LENGTH + PADDING_M), y2px(0))
  ctx.stroke()

  // Baselines
  ctx.strokeStyle = isDark ? '#38bdf8' : '#0ea5e9' // sky-400/500
  const baselineY = y2px(0)
  // Left baseline at x=0
  ctx.beginPath()
  ctx.moveTo(x2px(0), baselineY - 12)
  ctx.lineTo(x2px(0), baselineY)
  ctx.stroke()
  // Right baseline at x=COURT_LENGTH
  ctx.beginPath()
  ctx.moveTo(x2px(COURT_LENGTH), baselineY - 12)
  ctx.lineTo(x2px(COURT_LENGTH), baselineY)
  ctx.stroke()

  // Service lines
  ctx.strokeStyle = isDark ? '#34d399' : '#22c55e' // green-400/500
  ctx.beginPath()
  ctx.moveTo(x2px(SERVICE_LINE_LEFT), baselineY - 10)
  ctx.lineTo(x2px(SERVICE_LINE_LEFT), baselineY)
  ctx.stroke()
  ctx.beginPath()
  ctx.moveTo(x2px(SERVICE_LINE_RIGHT), baselineY - 10)
  ctx.lineTo(x2px(SERVICE_LINE_RIGHT), baselineY)
  ctx.stroke()

  // Net
  ctx.strokeStyle = isDark ? '#fca5a5' : '#ef4444' // red-300/500
  ctx.lineWidth = 3
  ctx.beginPath()
  ctx.moveTo(x2px(NET_X), y2px(0))
  ctx.lineTo(x2px(NET_X), y2px(NET_HEIGHT_CENTER))
  ctx.stroke()

  // Labels
  ctx.fillStyle = isDark ? '#cbd5e1' : '#64748b' // slate-300 / slate-500
  ctx.font = '12px ui-sans-serif, system-ui, -apple-system, Segoe UI'
  ctx.textAlign = 'center'
  ctx.fillText('Baseline', x2px(0), y2px(0) - 16)
  ctx.fillText('Service line', x2px(SERVICE_LINE_LEFT), y2px(0) - 16)
  ctx.fillText('NET', x2px(NET_X), y2px(NET_HEIGHT_CENTER) - 8)
  ctx.fillText('Service line', x2px(SERVICE_LINE_RIGHT), y2px(0) - 16)
  ctx.fillText('Baseline', x2px(COURT_LENGTH), y2px(0) - 16)

  ctx.restore()
}

function drawTrajectory(
  ctx: CanvasRenderingContext2D,
  pts: PathPoint[],
  color: string,
  x2px: (x: number) => number,
  y2px: (y: number) => number,
  showDots = true
) {
  if (pts.length < 2) return
  ctx.save()
  ctx.lineWidth = 2.5
  ctx.strokeStyle = color

  ctx.beginPath()
  ctx.moveTo(x2px(pts[0].x), y2px(pts[0].y))
  for (let i = 1; i < pts.length; i++)
    ctx.lineTo(x2px(pts[i].x), y2px(pts[i].y))
  ctx.stroke()

  if (showDots) {
    ctx.fillStyle = color
    for (
      let i = 0;
      i < pts.length;
      i += Math.max(1, Math.floor(pts.length / 40))
    ) {
      ctx.beginPath()
      ctx.arc(x2px(pts[i].x), y2px(pts[i].y), 2.25, 0, Math.PI * 2)
      ctx.fill()
    }
  }
  ctx.restore()
}

function drawLandingMarker(
  ctx: CanvasRenderingContext2D,
  isDark: boolean,
  outcome: Outcome,
  color: string,
  x2px: (x: number) => number,
  y2px: (y: number) => number
) {
  ctx.save()
  ctx.fillStyle = color
  ctx.strokeStyle = color
  ctx.lineWidth = 2

  if (
    outcome.kind === 'in' ||
    outcome.kind === 'long' ||
    outcome.kind === 'short'
  ) {
    const y = y2px(0)
    const x = x2px(outcome.landingX)
    ctx.beginPath()
    ctx.moveTo(x, y - 10)
    ctx.lineTo(x, y + 10)
    ctx.stroke()

    ctx.font = '12px ui-sans-serif, system-ui'
    ctx.textAlign = 'center'
    const label =
      outcome.kind === 'in' ? 'IN' : outcome.kind === 'short' ? 'SHORT' : 'LONG'
    ctx.fillText(label, x, y - 14)
  }

  if (outcome.kind === 'net') {
    const x = x2px(NET_X) + 8
    const y = y2px(NET_HEIGHT_CENTER) - 8
    ctx.font = '12px ui-sans-serif, system-ui'
    ctx.fillStyle = isDark ? '#fca5a5' : color
    ctx.fillText('INTO NET', x, y)
  }
  ctx.restore()
}

function useResizeObserver(ref: React.RefObject<HTMLDivElement | null>) {
  const [size, setSize] = useState<{ width: number; height: number }>({
    width: 0,
    height: 0,
  })
  useEffect(() => {
    const el = ref.current
    if (!el) return
    const ro = new ResizeObserver(() => {
      setSize({
        width: el.clientWidth,
        height: Math.max(CANVAS_MIN_HEIGHT, Math.round(el.clientWidth * 0.42)),
      })
    })
    ro.observe(el)
    setSize({
      width: el.clientWidth,
      height: Math.max(CANVAS_MIN_HEIGHT, Math.round(el.clientWidth * 0.42)),
    })
    return () => ro.disconnect()
  }, [ref])
  return size
}

// ---- Sensible defaults (roughly intermediate vs no-spin) ----
const defaultA: ShotInput = {
  speedKmh: 110,
  angleDeg: 9,
  spinRpm: 100,
  contactHeightM: 0.75,
  distFromNetM: 11,
  color: '#06b6d4',
  label: 'A',
}

const defaultB: ShotInput = {
  speedKmh: 110,
  angleDeg: 9,
  spinRpm: 1500,
  contactHeightM: 0.75,
  distFromNetM: 11,
  color: '#f97316',
  label: 'B',
}

function Slider({
  label,
  value,
  min,
  max,
  step,
  onChange,
  unit,
  help,
}: {
  label: string
  value: number
  min: number
  max: number
  step?: number
  onChange: (v: number) => void
  unit?: string
  help?: string
}) {
  return (
    <label className="flex flex-col">
      <div className="flex items-baseline justify-between">
        <span className="text-slate-600 dark:text-slate-300 text-sm">
          {label}
        </span>
        <span className="text-slate-900 dark:text-slate-100 text-sm tabular-nums">
          {value.toFixed(step && step < 1 ? 2 : 0)}
          {unit}
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step ?? 1}
        value={value}
        onChange={e => onChange(Number(e.target.value))}
        className="mt-1 w-full accent-sky-500"
      />
      {help && (
        <span className="text-[11px] text-slate-500 dark:text-slate-400 mt-0.5">
          {help}
        </span>
      )}
    </label>
  )
}

export default function TennisTrajectoryDemo() {
  const [shotA, setShotA] = useState<ShotInput>(defaultA)
  const [shotB, setShotB] = useState<ShotInput>(defaultB)
  const [showA, setShowA] = useState(true)
  const [showB, setShowB] = useState(true)
  const [advancedOpen, setAdvancedOpen] = useState(false)
  const [physics, setPhysics] = useState<PhysicsToggles>({
    Cd: DRAG_COEFF_DEFAULT,
    magnusCoeff: MAGNUS_COEFF_DEFAULT,
  })

  const prefersDark = usePrefersDark()

  const containerRef = useRef<HTMLDivElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const { width } = useResizeObserver(containerRef)
  const height = Math.max(CANVAS_MIN_HEIGHT, Math.round(width * 0.42))

  // Simulate
  const resA = useMemo(
    () => (showA ? simulateShot(shotA, physics) : null),
    [shotA, physics, showA]
  )
  const resB = useMemo(
    () => (showB ? simulateShot(shotB, physics) : null),
    [shotB, physics, showB]
  )

  // World bounds for scaling: include left baseline (x=0) and both start points
  const startXA = NET_X - shotA.distFromNetM
  const startXB = NET_X - shotB.distFromNetM
  const worldMinX = Math.min(0, startXA, startXB) - PADDING_M
  const worldMaxX = COURT_LENGTH + PADDING_M
  const worldMaxY = Math.max(3.5, resA?.peakY ?? 0, resB?.peakY ?? 0) + 0.75

  const x2px = useCallback(
    (x: number) => {
      const pad = 16 // px padding
      return (
        pad + ((x - worldMinX) / (worldMaxX - worldMinX)) * (width - 2 * pad)
      )
    },
    [worldMinX, worldMaxX, width]
  )

  const y2px = useCallback(
    (y: number) => {
      const pad = 12
      const yClamped = Math.max(0, y)
      return height - pad - (yClamped / worldMaxY) * (height - 2 * pad)
    },
    [worldMaxY, height]
  )

  // Draw
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const dpr = window.devicePixelRatio || 1
    canvas.width = width * dpr
    canvas.height = height * dpr
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)

    // Clear
    ctx.clearRect(0, 0, width, height)

    // Court
    drawCourt(ctx, prefersDark, width, height, x2px, y2px)

    // Far-out shading
    ctx.save()
    ctx.fillStyle = prefersDark
      ? 'rgba(244,63,94,0.08)'
      : 'rgba(244,63,94,0.06)'
    ctx.fillRect(
      x2px(COURT_LENGTH),
      y2px(worldMaxY),
      x2px(COURT_LENGTH + PADDING_M) - x2px(COURT_LENGTH),
      y2px(0) - y2px(worldMaxY)
    )
    ctx.restore()

    // Trajectories
    if (resA && showA) {
      drawTrajectory(ctx, resA.pts, shotA.color, x2px, y2px)
      drawLandingMarker(ctx, prefersDark, resA.outcome, shotA.color, x2px, y2px)
    }
    if (resB && showB) {
      drawTrajectory(ctx, resB.pts, shotB.color, x2px, y2px)
      drawLandingMarker(ctx, prefersDark, resB.outcome, shotB.color, x2px, y2px)
    }

    // Net clearance badges
    const badge = (res: SimResult | null, color: string, label: string) => {
      if (!res || res.yAtNet === undefined) return
      const clearance = res.yAtNet - (NET_HEIGHT_CENTER + BALL_RADIUS)
      const txt = `${label}: ${clearance >= 0 ? '+' : ''}${(
        clearance * 100
      ).toFixed(0)} cm`
      const x = x2px(NET_X) + 10
      const y = y2px(NET_HEIGHT_CENTER) + (label === 'A' ? -28 : -12)
      ctx.save()
      ctx.fillStyle = prefersDark ? '#e2e8f0' : '#0f172a' // slate-200 / slate-900
      const w = ctx.measureText(txt).width + 25
      ctx.fillRect(x - 4, y - 12, w, 18)
      ctx.fillStyle = prefersDark ? '#0f172a' : color
      ctx.font = '12px ui-sans-serif, system-ui'
      ctx.fillText(txt, x + 1, y + 2)
      ctx.restore()
    }
    badge(resA, shotA.color, 'A')
    badge(resB, shotB.color, 'B')
  }, [
    width,
    height,
    x2px,
    y2px,
    resA,
    resB,
    shotA.color,
    shotB.color,
    showA,
    showB,
    worldMaxY,
    prefersDark,
  ])

  const describe = (res: SimResult | null) => {
    if (!res) return 'Hidden'
    switch (res.outcome.kind) {
      case 'net':
        return `INTO NET (clearance ${(res.outcome.clearanceM * 100).toFixed(
          0
        )} cm)`
      case 'short':
        return `SHORT: lands ${res.outcome.landingX.toFixed(
          2
        )} m from your baseline`
      case 'in':
        return `IN: lands ${res.outcome.landingX.toFixed(
          2
        )} m from your baseline`
      case 'long':
        return `LONG: lands ${res.outcome.landingX.toFixed(
          2
        )} m (beyond far baseline)`
      case 'airlong':
        return `LONG (still airborne past far baseline)`
    }
  }

  const resetDefaults = () => {
    setShotA(defaultA)
    setShotB(defaultB)
    setPhysics({ Cd: DRAG_COEFF_DEFAULT, magnusCoeff: MAGNUS_COEFF_DEFAULT })
    setShowA(true)
    setShowB(true)
  }

  // Presets
  const presets = {
    beginner: {
      speedKmh: 75,
      angleDeg: 15,
      spinRpm: 250,
      contactHeightM: 0.6,
      distFromNetM: 11,
    },
    intermediate: {
      speedKmh: 105,
      angleDeg: 9,
      spinRpm: 1500,
      contactHeightM: 0.7,
      distFromNetM: 12,
    },
    pro: {
      speedKmh: 130,
      angleDeg: 8.5,
      spinRpm: 3000,
      contactHeightM: 0.8,
      distFromNetM: 13,
    },
  } as const

  const setPresetA = (key: keyof typeof presets) =>
    setShotA(s => ({ ...s, ...presets[key] }))

  const syncAToB = () => setShotB({ ...shotA, label: 'B', color: shotB.color })

  return (
    <div className="mx-auto max-w-6xl p-4">
      <h1 className="text-2xl font-semibold tracking-tight text-slate-900 dark:text-slate-100">
        Tennis Ball Trajectory - Spin, Speed & Angle
      </h1>
      <p className="text-sm text-slate-600 dark:text-slate-400 mt-1">
        Side-view demo with drag & Magnus. Compare two shots and see net
        clearance and landing.
      </p>

      {/* Presets & Utilities */}
      <div className="mt-3 flex flex-wrap items-center gap-2">
        <span className="text-xs text-slate-500 dark:text-slate-400">
          Presets:
        </span>
        <button
          onClick={() => setPresetA('beginner')}
          className="rounded-2xl bg-slate-200 dark:bg-slate-700 text-slate-800 dark:text-slate-100 px-3 py-1.5 text-xs hover:bg-slate-300 dark:hover:bg-slate-600"
        >
          Beginner
        </button>
        <button
          onClick={() => setPresetA('intermediate')}
          className="rounded-2xl bg-slate-200 dark:bg-slate-700 text-slate-800 dark:text-slate-100 px-3 py-1.5 text-xs hover:bg-slate-300 dark:hover:bg-slate-600"
        >
          Intermediate
        </button>
        <button
          onClick={() => setPresetA('pro')}
          className="rounded-2xl bg-slate-200 dark:bg-slate-700 text-slate-800 dark:text-slate-100 px-3 py-1.5 text-xs hover:bg-slate-300 dark:hover:bg-slate-600"
        >
          Pro
        </button>
        <div className="mx-1 h-5 w-px bg-slate-300 dark:bg-slate-700" />
        <button
          onClick={syncAToB}
          className="rounded-2xl bg-sky-600 text-white px-3 py-1.5 text-xs shadow hover:bg-sky-500"
        >
          Sync A → B
        </button>
        <div className="mx-1 h-5 w-px bg-slate-300 dark:bg-slate-700" />
        <button
          onClick={() => setAdvancedOpen(v => !v)}
          className="rounded-2xl bg-slate-200 dark:bg-slate-700 text-slate-800 dark:text-slate-100 px-3 py-1.5 text-xs hover:bg-slate-300 dark:hover:bg-slate-600"
        >
          {advancedOpen ? 'Hide' : 'Show'} advanced physics
        </button>
        <button
          onClick={resetDefaults}
          className="rounded-2xl bg-slate-900 dark:bg-slate-100 text-white dark:text-slate-900 px-3 py-1.5 text-xs shadow hover:bg-slate-800 dark:hover:bg-white"
        >
          Reset defaults
        </button>
      </div>

      {/* Controls */}
      <div className="mt-4 grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Shot A */}
        <div className="rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 p-4 shadow-sm">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <span
                className="inline-flex h-3 w-3 rounded-full"
                style={{ backgroundColor: shotA.color }}
              />
              <h2 className="font-medium text-slate-900 dark:text-slate-100">
                Trajectory A
              </h2>
            </div>
            <label className="text-sm flex items-center gap-2 text-slate-700 dark:text-slate-200">
              <input
                type="checkbox"
                className="h-4 w-4"
                checked={showA}
                onChange={e => setShowA(e.target.checked)}
              />{' '}
              Show
            </label>
          </div>

          <div className="mt-3 grid grid-cols-2 md:grid-cols-3 gap-3 text-sm">
            <Slider
              label="Speed"
              value={shotA.speedKmh}
              min={30}
              max={200}
              step={1}
              unit=" km/h"
              onChange={v => setShotA(s => ({ ...s, speedKmh: v }))}
            />
            <Slider
              label="Angle"
              value={shotA.angleDeg}
              min={-2}
              max={25}
              step={0.1}
              unit="°"
              onChange={v => setShotA(s => ({ ...s, angleDeg: v }))}
            />
            <Slider
              label="Spin"
              value={shotA.spinRpm}
              min={-3000}
              max={5000}
              step={50}
              unit=" rpm"
              help="+ = topspin, − = backspin"
              onChange={v => setShotA(s => ({ ...s, spinRpm: v }))}
            />
            <Slider
              label="Contact height"
              value={shotA.contactHeightM}
              min={0.4}
              max={1.1}
              step={0.01}
              unit=" m"
              onChange={v => setShotA(s => ({ ...s, contactHeightM: v }))}
            />
            <Slider
              label="Distance from net"
              value={shotA.distFromNetM}
              min={6}
              max={16}
              step={0.1}
              unit=" m"
              onChange={v => setShotA(s => ({ ...s, distFromNetM: v }))}
            />
          </div>

          <p className="mt-2 text-sm text-slate-800 dark:text-slate-200">
            <span className="font-medium">Status:</span> {describe(resA)}
          </p>
        </div>

        {/* Shot B */}
        <div className="rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 p-4 shadow-sm">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <span
                className="inline-flex h-3 w-3 rounded-full"
                style={{ backgroundColor: shotB.color }}
              />
              <h2 className="font-medium text-slate-900 dark:text-slate-100">
                Trajectory B
              </h2>
            </div>
            <label className="text-sm flex items-center gap-2 text-slate-700 dark:text-slate-200">
              <input
                type="checkbox"
                className="h-4 w-4"
                checked={showB}
                onChange={e => setShowB(e.target.checked)}
              />{' '}
              Show
            </label>
          </div>

          <div className="mt-3 grid grid-cols-2 md:grid-cols-3 gap-3 text-sm">
            <Slider
              label="Speed"
              value={shotB.speedKmh}
              min={30}
              max={200}
              step={1}
              unit=" km/h"
              onChange={v => setShotB(s => ({ ...s, speedKmh: v }))}
            />
            <Slider
              label="Angle"
              value={shotB.angleDeg}
              min={-2}
              max={25}
              step={0.1}
              unit="°"
              onChange={v => setShotB(s => ({ ...s, angleDeg: v }))}
            />
            <Slider
              label="Spin"
              value={shotB.spinRpm}
              min={-3000}
              max={5000}
              step={50}
              unit=" rpm"
              help="+ = topspin, − = backspin"
              onChange={v => setShotB(s => ({ ...s, spinRpm: v }))}
            />
            <Slider
              label="Contact height"
              value={shotB.contactHeightM}
              min={0.4}
              max={1.1}
              step={0.01}
              unit=" m"
              onChange={v => setShotB(s => ({ ...s, contactHeightM: v }))}
            />
            <Slider
              label="Distance from net"
              value={shotB.distFromNetM}
              min={6}
              max={16}
              step={0.1}
              unit=" m"
              onChange={v => setShotB(s => ({ ...s, distFromNetM: v }))}
            />
          </div>

          <p className="mt-2 text-sm text-slate-800 dark:text-slate-200">
            <span className="font-medium">Status:</span> {describe(resB)}
          </p>
        </div>
      </div>

      {/* Canvas */}
      <div
        ref={containerRef}
        className="mt-4 rounded-2xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-900 p-3"
      >
        <canvas
          ref={canvasRef}
          style={{ width: width + 'px', height: height + 'px' }}
        />
      </div>

      {/* Advanced physics panel */}
      {advancedOpen && (
        <div className="mt-3 rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 p-4 text-sm">
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            <label className="flex flex-col">
              <span className="text-slate-600 dark:text-slate-300">
                Drag coefficient Cd
              </span>
              <input
                type="number"
                value={physics.Cd}
                step={0.05}
                min={0.3}
                max={1.0}
                onChange={e =>
                  setPhysics(p => ({ ...p, Cd: Number(e.target.value) }))
                }
                className="mt-1 h-9 rounded-md border border-slate-300 dark:border-slate-600 bg-white dark:bg-slate-700 px-2 text-slate-900 dark:text-slate-100 outline-none focus:ring-2 focus:ring-sky-400"
              />
            </label>
            <label className="flex flex-col">
              <span className="text-slate-600 dark:text-slate-300">
                Magnus coeff
              </span>
              <input
                type="number"
                value={physics.magnusCoeff}
                step={0.00005}
                min={0}
                max={0.002}
                onChange={e =>
                  setPhysics(p => ({
                    ...p,
                    magnusCoeff: Number(e.target.value),
                  }))
                }
                className="mt-1 h-9 rounded-md border border-slate-300 dark:border-slate-600 bg-white dark:bg-slate-700 px-2 text-slate-900 dark:text-slate-100 outline-none focus:ring-2 focus:ring-sky-400"
              />
            </label>
            <div className="flex items-end text-[12px] text-slate-600 dark:text-slate-400">
              <p>
                Larger Cd = more drag; larger Magnus = stronger dip/float per
                rpm. Defaults: Cd≈0.6, Magnus≈0.0004.
              </p>
            </div>
          </div>
        </div>
      )}

      <div className="mt-6 text-xs text-slate-600 dark:text-slate-400 leading-relaxed">
        <p>
          Model notes: quadratic air drag with Cd, and lift via Magnus force
          proportional to spin (rpm) and ball speed. Court scale is real (23.77
          m). Net clearance accounts for ball radius (must clear 0.914 m +
          0.0335 m).
        </p>
      </div>
    </div>
  )
}
