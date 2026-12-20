// The trained pair, run in the browser. Same arithmetic as train/game.py: tanh hidden layer, argmax per signal, dot-product pick.
const layer = (x, W, b, act) => b[0].map((bj, j) => { let s = bj; for (let i = 0; i < x.length; i++) if (x[i]) s += x[i] * W[i][j]; return act ? Math.tanh(s) : s })
const argmax = (a) => a.reduce((m, v, i) => (v > a[m] ? i : m), 0)
const feat = (o, ns, nc) => { const x = Array(ns + nc).fill(0); x[Math.floor(o / nc)] = 1; x[ns + (o % nc)] = 1; return x }
export function speak(w, o, { ns = 5, nc = 5, V = 10, L = 2 } = {}) {
  const y = layer(layer(feat(o, ns, nc), w.s1, w.s1b, true), w.s2, w.s2b)
  return Array.from({ length: L }, (_, l) => argmax(y.slice(l * V, (l + 1) * V)))
}
export function scores(w, msg, line, { ns = 5, nc = 5, V = 10 } = {}) {
  const x = Array(w.r1.length).fill(0); msg.forEach((m, l) => { x[l * V + m] = 1 })
  const h = layer(layer(x, w.r1, w.r1b, true), w.r2, w.r2b)
  return line.map((o) => { const e = layer(layer(feat(o, ns, nc), w.o1, w.o1b, true), w.o2, w.o2b); return e.reduce((s, v, i) => s + v * h[i], 0) })
}
export const listen = (w, msg, line, g) => line[argmax(scores(w, msg, line, g))]
