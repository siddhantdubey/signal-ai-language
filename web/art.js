// Everything drawn: 5 shapes x 5 colours, 10 made-up signal marks, the two players. Plain Canvas 2D and SVG path strings.
// Object o = shape * 5 + colour.
export const PAPER = '#fbf9f4', GRID = '#eae6dc', INK = '#222b31', HAIR = '#d6cebc', GOOD = '#348c54', BAD = '#d03e30'
export const COLOURS = [[230, 92, 70], [38, 150, 136], [240, 178, 50], [84, 124, 206], [186, 104, 166]]
export const COLOUR_NAMES = ['red', 'green', 'yellow', 'blue', 'pink']
export const SHAPE_NAMES = ['circle', 'square', 'triangle', 'star', 'heart']
const SEND = [88, 102, 124], RECV = [206, 182, 142], TRAY = '#f4ead6'
const rgb = (c) => `rgb(${c.map(Math.round).join(',')})`
export const colourOf = (o) => rgb(COLOURS[o % 5])
export const nameOf = (o) => `${COLOUR_NAMES[o % 5]} ${SHAPE_NAMES[Math.floor(o / 5)]}`
const cl = (x) => Math.max(0, Math.min(1, x)), lerp = (a, b, t) => a + (b - a) * t
const backOut = (t) => { const c = 1.70158; return 1 + (c + 1) * (t - 1) ** 3 + c * (t - 1) ** 2 }
const f = (v) => +v.toFixed(2)
const poly = (pts) => 'M' + pts.map((p) => `${f(p[0])} ${f(p[1])}`).join('L') + 'Z'

/** SVG path string of shape k at radius r, centred on 0,0 (also fed to Path2D for the canvas) */
export function shapeD(k, r) {
  if (k === 0) { const R = f(r * 0.92); return `M${-R} 0A${R} ${R} 0 1 0 ${R} 0A${R} ${R} 0 1 0 ${-R} 0Z` }
  if (k === 1) {
    const a = r * 0.84, c = r * 0.14, s = f
    return `M${s(-a + c)} ${s(-a)}H${s(a - c)}Q${s(a)} ${s(-a)} ${s(a)} ${s(-a + c)}V${s(a - c)}Q${s(a)} ${s(a)} ${s(a - c)} ${s(a)}H${s(-a + c)}Q${s(-a)} ${s(a)} ${s(-a)} ${s(a - c)}V${s(-a + c)}Q${s(-a)} ${s(-a)} ${s(-a + c)} ${s(-a)}Z`
  }
  if (k === 2) return poly([[0, -r * 0.98], [r * 1.02, r * 0.8], [-r * 1.02, r * 0.8]])
  if (k === 3) return poly(Array.from({ length: 10 }, (_, i) => {
    const a = -Math.PI / 2 + (i * Math.PI) / 5, q = i % 2 ? r * 0.48 : r * 1.08
    return [q * Math.cos(a), q * Math.sin(a) + r * 0.06]
  }))
  const s = f
  return `M0 ${s(r * 0.95)}C${s(-r * 1.5)} ${s(-r * 0.1)} ${s(-r * 0.85)} ${s(-r * 1.2)} 0 ${s(-r * 0.4)}C${s(r * 0.85)} ${s(-r * 1.2)} ${s(r * 1.5)} ${s(-r * 0.1)} 0 ${s(r * 0.95)}Z`
}

// ---- the ten signals: strokes in a -1..1 box
const PI = Math.PI
const arc = (cx, cy, r, a0, a1, n = 18) => Array.from({ length: n + 1 }, (_, i) => { const t = a0 + ((a1 - a0) * i) / n; return [cx + r * Math.cos(t), cy + r * Math.sin(t)] })
export const MARKS = [
  [[[-0.8, -0.7], [0.8, -0.7]], [[-0.8, 0], [0.8, 0]], [[-0.8, 0.7], [0.8, 0.7]]],                        // three bars
  [[[-0.85, 0.6], [-0.4, -0.65], [0, 0.6], [0.4, -0.65], [0.85, 0.6]]],                                  // zigzag
  [Array.from({ length: 40 }, (_, i) => { const t = (i / 39) * 4.3 * PI, q = 0.06 + 0.86 * (i / 39); return [q * Math.cos(t), q * Math.sin(t)] })], // spiral
  [[[0, 0.95], [0, -0.9]], [[-0.8, -0.85], [-0.8, -0.2], [-0.5, 0.2], [0.5, 0.2], [0.8, -0.2], [0.8, -0.85]]],  // fork
  [[...arc(0, 0.35, 0.85, PI, 2 * PI)], [[-0.85, 0.8], [0.85, 0.8]]],                                     // dome over a bar
  [[[-0.75, -0.8], [0.75, -0.8], [-0.75, 0.8], [0.75, 0.8], [-0.75, -0.8]]],                              // hourglass
  [[[0, -0.95], [0, 0.95]], [[-0.8, -0.9], [0, -0.3], [0.8, -0.9]], [[-0.8, -0.05], [0, 0.55], [0.8, -0.05]]], // feathered stem
  [[...arc(-0.1, -0.3, 0.58, 0.25 * PI, 2.25 * PI), [0.9, 0.95]]],                                        // loop with a tail
  [[[-0.8, -0.05], [0, -0.8], [0.8, -0.05]], [[-0.8, 0.75], [0, 0], [0.8, 0.75]]],                        // double peak
  [0, 1].map((k) => Array.from({ length: 25 }, (_, i) => [-0.9 + (1.8 * i) / 24, (k ? 0.42 : -0.42) + 0.27 * Math.sin((i / 24) * 2 * PI)])), // two waves
]
export const markD = (m, r = 1) => MARKS[m].map((s) => 'M' + s.map((q) => `${f(q[0] * r)} ${f(q[1] * r)}`).join('L')).join('')

// ---- HTML snippets
export const objectSvg = (o, fill) => `<svg viewBox="-27 -27 54 54"><path d="${shapeD(Math.floor(o / 5), 23)}" fill="${fill ?? colourOf(o)}" stroke="${INK}" stroke-width="3" stroke-linejoin="round"/></svg>`
export const markSvg = (m) => `<svg viewBox="-1.2 -1.2 2.4 2.4"><path d="${markD(m)}" fill="none" stroke="${INK}" stroke-width=".25" stroke-linecap="round" stroke-linejoin="round"/></svg>`

// ---- canvas drawing
function object(g, o, x, y, r, rot = 0) {
  if (r <= 0.5) return
  g.save(); g.translate(x, y); g.rotate(rot)
  const p = new Path2D(shapeD(Math.floor(o / 5), r))
  g.fillStyle = colourOf(o); g.fill(p)
  g.strokeStyle = INK; g.lineWidth = Math.max(3, r * 0.09); g.lineJoin = 'round'; g.stroke(p)
  g.restore()
}
function token(g, m, x, y, r, rot = 0) {
  g.save(); g.translate(x, y); g.rotate(rot)
  g.beginPath(); g.roundRect(-r, -r, 2 * r, 2 * r, r * 0.36)
  g.fillStyle = '#fff'; g.fill(); g.strokeStyle = INK; g.lineWidth = Math.max(3, r * 0.07); g.stroke()
  const q = r * 0.58
  g.lineWidth = Math.max(4, q * 0.24); g.lineCap = 'round'; g.lineJoin = 'round'; g.stroke(new Path2D(markD(m, q)))
  g.restore()
}
function ellipse(g, x, y, rx, ry, fill, stroke, w) {
  g.beginPath(); g.ellipse(x, y, Math.max(0, rx), Math.max(0, ry), 0, 0, 2 * PI)
  if (fill) { g.fillStyle = fill; g.fill() }
  if (stroke) { g.strokeStyle = stroke; g.lineWidth = w; g.stroke() }
}

/** a player standing on (x, y), about 2s wide and 2.2s tall; dir +1 faces right. mood -1 sad .. 1 happy; mouth 0..1 open */
function player(g, x, y, s, dir, body, p = {}) {
  const t = p.t ?? 0, breathe = Math.sin(t * 5 + (dir > 0 ? 0 : 1.7)), mood = p.mood ?? 0, hop = p.hop ?? 0
  ellipse(g, x, y + s * 0.02, s * (0.9 - 0.25 * cl(hop)), s * 0.09, HAIR)
  g.save()
  g.translate(x, y - s * 0.55 * hop); g.rotate((p.lean ?? 0) * 0.16 * dir); g.scale(1 + 0.018 * breathe, 1 - 0.022 * breathe)
  const shade = rgb(body.map((v) => v * 0.8)), light = rgb(body.map((v) => v + (255 - v) * 0.28)), w = s * 0.055
  g.strokeStyle = INK; g.lineJoin = 'round'; g.lineCap = 'round'
  for (const k of [-1, 1]) { g.beginPath(); g.roundRect(k * s * 0.42 - s * 0.16, -s * 0.2, s * 0.32, s * 0.2, s * 0.09); g.fillStyle = shade; g.fill(); g.lineWidth = w; g.stroke() }
  const ax = dir * s * (0.1 + 0.04 * breathe)
  g.beginPath(); g.moveTo(0, -s * 1.86); g.lineTo(ax, -s * 2.12); g.lineWidth = w; g.stroke()
  ellipse(g, ax, -s * 2.14, s * 0.09, s * 0.09, light, INK, w)
  g.beginPath(); g.moveTo(-s * 0.9, -s * 0.2)
  g.bezierCurveTo(-s * 1.02, -s * 1.3, -s * 0.8, -s * 1.9, 0, -s * 1.9); g.bezierCurveTo(s * 0.8, -s * 1.9, s * 1.02, -s * 1.3, s * 0.9, -s * 0.2)
  g.quadraticCurveTo(s * 0.86, -s * 0.1, s * 0.7, -s * 0.1); g.lineTo(-s * 0.7, -s * 0.1); g.quadraticCurveTo(-s * 0.86, -s * 0.1, -s * 0.9, -s * 0.2); g.closePath()
  g.fillStyle = rgb(body); g.fill(); g.lineWidth = w * 1.2; g.stroke()
  g.globalAlpha = 0.75; ellipse(g, dir * s * 0.14, -s * 0.5, s * 0.5, s * 0.3, light); g.globalAlpha = 1
  const [lx, ly] = p.look ?? [dir, 0], n = Math.hypot(lx, ly) || 1
  const bl = ((t * 0.7 + (dir > 0 ? 0.2 : 0.55)) % 1.6) < 0.06 ? 1 : 0
  for (const k of [-1, 1]) {
    const ex = dir * s * 0.2 + k * s * 0.32, ey = -s * 1.34, er = s * 0.27
    ellipse(g, ex, ey, er, er * (1 - 0.9 * bl), '#fff', INK, w)
    if (bl < 0.5) {
      ellipse(g, ex + (lx / n) * er * 0.42, ey + (ly / n) * er * 0.42, er * 0.5, er * 0.5, INK)
      ellipse(g, ex + (lx / n) * er * 0.42 - er * 0.16, ey + (ly / n) * er * 0.42 - er * 0.18, er * 0.15, er * 0.15, '#fff')
    }
  }
  const mx = dir * s * 0.22, my = -s * 0.84, mo = cl(p.mouth ?? 0)
  if (mo > 0.05) ellipse(g, mx, my, s * 0.17, s * 0.04 + s * 0.15 * mo, INK)
  else { g.beginPath(); g.moveTo(mx - s * 0.2, my - s * 0.02 * mood); g.quadraticCurveTo(mx, my + s * 0.2 * mood, mx + s * 0.2, my - s * 0.02 * mood); g.lineWidth = w * 1.25; g.stroke() }
  g.restore()
}
function verdict(g, ok, x, y, r, u) {
  if (u <= 0) return
  const s = r * (0.5 + 0.5 * backOut(cl(u))), q = s * 0.46
  ellipse(g, x, y, s, s, ok ? GOOD : BAD, PAPER, 5)
  g.beginPath()
  if (ok) { g.moveTo(x - q, y); g.lineTo(x - q * 0.25, y + q * 0.7); g.lineTo(x + q, y - q * 0.7) }
  else { g.moveTo(x - q, y - q); g.lineTo(x + q, y + q); g.moveTo(x + q, y - q); g.lineTo(x - q, y + q) }
  g.strokeStyle = PAPER; g.lineWidth = s * 0.2; g.lineCap = 'round'; g.stroke()
}

// Stage layout in a 1080 x 640 box.
export const BOX = { w: 1080, h: 640 }
const S = { s: [196, 614, 160], r: [884, 614, 160], obj: [196, 160, 76], slots: [0, 1, 2, 3, 4].map((i) => [444 + i * 126, 98]), sr: 55, tok: 62, arc: 70, dots: [[0.3, 14], [0.72, 8]] }

/** One round of the game as a pure function of u (0..1): R = {target, msg, lineup, pick}. t = clock for idle motion. */
export function drawRound(g, R, u, t) {
  g.fillStyle = PAPER; g.fillRect(0, 0, BOX.w, BOX.h)
  g.beginPath(); const off = (t * 8) % 54
  for (let x = -54 + off; x < BOX.w + 54; x += 54) { g.moveTo(x, 0); g.lineTo(x, BOX.h) }
  for (let y = 0; y < BOX.h; y += 54) { g.moveTo(0, y); g.lineTo(BOX.w, y) }
  g.strokeStyle = GRID; g.lineWidth = 1.5; g.stroke()
  if (!R) return
  const ok = R.pick === R.target, L = R.msg.length, picked = cl((u - 0.6) / 0.1), seen = u > 0.6
  const from = [S.s[0] + S.s[2] * 0.86, S.s[1] - S.s[2] * 0.72], to = [S.r[0] - S.r[2] * 0.55, S.r[1] - S.r[2] * 1.0]
  const fly = R.msg.map((_, k) => (u - 0.04 - k * 0.13) / 0.36), talking = fly.some((v) => v > -0.12 && v < 0.3)
  const hop = seen && ok ? Math.abs(Math.sin(((u - 0.62) / 0.38) * PI * 2)) * 0.28 : 0
  const mood = seen ? (ok ? 1 : -1) * picked : 0.25
  const pi = Math.max(0, R.lineup.indexOf(R.pick)), P = S.slots[pi]
  player(g, ...S.s, 1, SEND, { t, mouth: talking ? 0.55 + 0.45 * Math.sin(t * 40) : 0, mood, hop, look: u < 0.12 ? [0, -1] : [1, seen ? -0.5 : -0.05], lean: talking ? 1 : 0 })
  player(g, ...S.r, -1, RECV, { t, mood, hop: hop * 0.9, look: u > 0.45 ? [P[0] - S.r[0], P[1] - (S.r[1] - S.r[2] * 1.3)] : [-1, -0.05], lean: seen && !ok ? -1 : 0.4 })
  // the object only the sender sees
  object(g, R.target, S.obj[0], S.obj[1] + 5 * Math.sin(t * 7), S.obj[2] * backOut(cl(u / 0.14 + 0.35)), 0.07 * Math.sin(t * 5.2))
  // the line-up, on a tray in the receiver's thoughts: only the receiver sees these
  const xs = S.slots.map((q) => q[0]), y0 = S.slots[0][1], pad = S.sr + 12, yb = y0 + pad, gap = S.r[1] - S.r[2] * 2.24 - yb
  g.beginPath(); g.roundRect(Math.min(...xs) - pad, y0 - pad, Math.max(...xs) - Math.min(...xs) + 2 * pad, 2 * pad, 26)
  g.fillStyle = TRAY; g.fill(); g.strokeStyle = rgb(RECV); g.lineWidth = 4; g.stroke()
  for (const [q, d] of S.dots) ellipse(g, S.r[0] - 8 + 14 * q, yb + gap * q + 2 * Math.sin(t * 6 + q * 4), d, d, TRAY, rgb(RECV), 4)
  R.lineup.forEach((q, i) => {
    const mine = i === pi && seen, r = S.sr * (mine ? 1 + 0.1 * backOut(picked) : 1), x = S.slots[i][0], y = S.slots[i][1] + 3 * Math.sin(t * 6 + i)
    g.beginPath(); g.roundRect(x - r, y - r, 2 * r, 2 * r, r * 0.22); g.fillStyle = '#fff'; g.fill()
    g.strokeStyle = mine ? (ok ? GOOD : BAD) : HAIR; g.lineWidth = 3 + 7 * (mine ? picked : 0); g.stroke()
    object(g, q, x, y, r * 0.62)
  })
  // signals in flight, then held between the two
  R.msg.forEach((m, k) => {
    const e0 = fly[k]
    if (e0 <= 0) return
    const e = cl(e0), mid = (S.s[0] + S.r[0]) / 2 + (k - (L - 1) / 2) * S.tok * 2.25
    const x = lerp(from[0], mid, 1 - (1 - e) ** 1.8), y = lerp(from[1], to[1], e) - S.arc * Math.sin(PI * e ** 1.5) + 4 * Math.sin(t * 8 + k * 2)
    token(g, m, x, y, S.tok * lerp(0.2, 1, cl(e * 1.7)), (1 - e) * -0.9 + 0.05 * Math.sin(t * 6 + k))
  })
  if (seen) verdict(g, ok, P[0] + S.sr * 0.82, P[1] + S.sr * 0.82, S.sr * 0.5, picked)
}
