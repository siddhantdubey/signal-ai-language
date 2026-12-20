// The browser player. Every pick on the page is computed here, live, from the trained weights (../core/nets.js).
import { speak, listen } from '../core/nets.js'
import { drawRound, BOX, objectSvg, markSvg, nameOf, colourOf, MARKS, SHAPE_NAMES, COLOUR_NAMES } from './art.js'

const $ = (q) => document.querySelector(q)
const load = async (p) => { const r = await fetch(new URL(p, import.meta.url)); if (!r.ok) throw Error(p + ' ' + r.status); return r.json() }
const [W, D] = await Promise.all([load('./assets/weights.json'), load('./assets/pairs.json')])
const all = Array.from({ length: 25 }, (_, i) => i)
const tok = (m) => `<span class="tok">${markSvg(m)}</span>`, pic = (o) => `<span class="obj">${objectSvg(o)}</span>`

let pair = 'clear', mode = 'play', queue = [], R = null, t0 = 0, chosen = null
const PACE = 2.4, HOLD = 1.1

function lineup(target) {                                   // target and four random others, in random order
  const rest = all.filter((o) => o !== target).sort(() => Math.random() - 0.5).slice(0, 4)
  rest.splice(Math.floor(Math.random() * 5), 0, target)
  return rest
}
function liveRound(target) {
  const msg = speak(W[pair], target), line = lineup(target)
  return { target, msg, lineup: line, pick: listen(W[pair], msg, line) }
}
function replayQueue() {                                    // real rounds from this pair's training log, early to late
  const P = D[pair], n = P.rounds.length, idx = Array.from({ length: 12 }, (_, i) => Math.round((i * (n - 1)) / 11))
  return idx.map((i) => { const q = P.rounds[i][0]; return { target: q[0], pick: q[1], msg: q.slice(2, 4), lineup: q.slice(4), step: D.step[i] } })
}
function next() {
  if (mode === 'replay') {
    if (!queue.length) queue = replayQueue()
    R = queue.shift()
  } else {
    R = liveRound(chosen ?? all[Math.floor(Math.random() * 25)]); chosen = null
  }
  t0 = performance.now()
  const unseen = D[pair].held.includes(R.target)
  $('#said').innerHTML = `${mode === 'replay' ? `<b>Training step ${R.step.toLocaleString()} of 10,000.</b> It` : 'It'} sends ${tok(R.msg[0])}${tok(R.msg[1])} for the ${nameOf(R.target)}${unseen ? ', <b>which it never trained on</b>' : ''}. ` +
    `The other player picks the ${nameOf(R.pick)}: <b class="${R.pick === R.target ? 'good' : 'bad'}">${R.pick === R.target ? 'right' : 'wrong'}</b>.`
  for (const [i, b] of [...$('#grid').children].entries()) b.setAttribute('aria-pressed', String(i === R.target))
  window.__round = R
}

const cv = $('#stage'), g = cv.getContext('2d')
function frame(now) {
  const w = Math.min(BOX.w, Math.round(cv.clientWidth * devicePixelRatio)) || BOX.w
  if (cv.width !== w) { cv.width = w; cv.height = Math.round((w * BOX.h) / BOX.w) }
  let u = (now - t0) / 1000 / PACE
  if (u > 1 + HOLD / PACE) { next(); u = 0 }
  g.setTransform(cv.width / BOX.w, 0, 0, cv.width / BOX.w, 0, 0)
  drawRound(g, R, Math.min(1, u), now / 1000)
  requestAnimationFrame(frame)
}

function grid() {
  $('#grid').innerHTML = all.map((o) => `<button aria-label="${nameOf(o)}" class="${D[pair].held.includes(o) ? 'new' : ''}">${objectSvg(o)}</button>`).join('')
  ;[...$('#grid').children].forEach((b, i) => { b.onclick = () => { setMode('play'); chosen = i; next() } })
}
function book() {
  const P = D[pair], ord = ['First signal', 'Second signal'], inv = (m, v) => Object.keys(m).filter((k) => m[k] === v).map(Number)
  $('#book').innerHTML = pair === 'clear'
    ? [[ord[P.shape_pos] + ' gives the shape', P.shape_fit, P.shape_map, SHAPE_NAMES, (v) => `<span class="obj">${objectSvg(v * 5, '#fff')}</span>`],
       [ord[P.colour_pos] + ' gives the colour', P.colour_fit, P.colour_map, COLOUR_NAMES, (v) => `<span class="obj"><span class="dot" style="background:${colourOf(v)}"></span></span>`]]
      .map(([head, fit, map, names, icon]) => `<p class="sub"><b>${head}</b> (true for ${fit} of 25 objects)</p><div class="cols">` +
        [0, 1, 2, 3, 4].map((v) => `<div class="def">${icon(v)}<span>${names[v]}</span><span>${inv(map, v).map(tok).join('')}</span></div>`).join('') + '</div>').join('') +
      '<p class="key">Read off the 20 trained objects only, then checked on all 25. Several marks on one row are synonyms.</p>'
    : `<p class="sub">No readable split here. The same signal turns up for different shapes and different colours. Its full code:</p><div class="table">` +
      all.map((o) => `<div class="row">${pic(o)} ${P.messages[o].map(tok).join('')}</div>`).join('') + '</div>'
}
let own = [0, 0]
function opening() {                                        // start "send your own" on an unseen object this pair gets right
  const P = D[pair], ok = (o) => P.pick_whole_grid[o] === o
  return [...P.messages[P.held.find(ok) ?? 0]]
}
function keys() {
  for (const p of [0, 1]) {
    $('#k' + p).innerHTML = MARKS.map((_, m) => `<button aria-label="signal ${m + 1}" aria-pressed="${own[p] === m}">${markSvg(m)}</button>`).join('')
    ;[...$('#k' + p).children].forEach((b, m) => { b.onclick = () => { own[p] = m; keys() } })
  }
  const pick = listen(W[pair], own, all), used = D[pair].messages.some((q) => q[0] === own[0] && q[1] === own[1])
  $('#own').innerHTML = `${tok(own[0])}${tok(own[1])} &rarr; ${pic(pick)} ${nameOf(pick)}${used ? '' : '. The sender never uses this combination, so this is the receiver making its own sense of it.'}`
}
function chart() {                                          // accuracy over training, log step axis
  const P = D[pair], X = (s) => 70 + (Math.log10(Math.max(1, s)) / 4) * 600, Y = (v) => 24 + (1 - v / 100) * 280
  const line = (ys, cls) => `<polyline class="${cls}" points="${D.step.map((s, i) => `${X(s).toFixed(1)},${Y(ys[i]).toFixed(1)}`).join(' ')}"/>`
  const ref = (v, txt) => `<line class="ref" x1="70" x2="680" y1="${Y(v)}" y2="${Y(v)}"/><text class="lab" x="680" y="${Y(v) + 26}" text-anchor="end">${txt}</text>`
  $('#chart').innerHTML = `<svg viewBox="0 0 710 352" role="img" aria-label="Accuracy over training">` +
    [0, 50, 100].map((v) => `<text class="ax" x="60" y="${Y(v) + 8}" text-anchor="end">${v}%</text>`).join('') +
    [1, 10, 100, 1000, 10000].map((s) => `<text class="ax" x="${X(s)}" y="342" text-anchor="middle">${s.toLocaleString()}</text>`).join('') +
    ref(20, 'guessing 20%') + ref(70.8, 'knowing only one part 70.8%') +
    line(D.mean.held_out, 'mean') + line(P.trained, 'tr') + line(P.held_out, 'un') + '</svg>' +
    `<p class="key"><span class="sw tr"></span>trained objects <span class="sw un"></span>never-seen objects (this pair) <span class="sw mean"></span>never-seen, average of all 100 pairs. Training step (log scale).</p>`
}
function setMode(m) {
  mode = m; queue = []
  for (const b of $('#mode').children) b.setAttribute('aria-pressed', String(b.dataset.m === m))
}
for (const b of $('#pair').children) b.onclick = () => {
  pair = b.dataset.k
  for (const q of $('#pair').children) q.setAttribute('aria-pressed', String(q === b))
  own = opening(); queue = []; grid(); book(); keys(); chart(); next()
}
for (const b of $('#mode').children) b.onclick = () => { setMode(b.dataset.m); next() }
$('#dict').onclick = () => {
  const open = $('#book').hidden
  $('#book').hidden = !open; $('#dict').setAttribute('aria-expanded', String(open)); $('#dict').textContent = open ? 'Hide the dictionary' : 'Show what the signals mean'
}
own = opening(); grid(); book(); keys(); chart()
chosen = D.clear.held.find((o) => D.clear.pick_whole_grid[o] === o)   // open on a never-seen object
const q = new URLSearchParams(location.search)               // e.g. ?pair=mess&mode=replay&dict=1
if (q.get('pair') === 'mess') $('#pair').children[1].click()
if (q.get('mode') === 'replay') setMode('replay')
if (q.get('dict')) $('#dict').click()
next(); requestAnimationFrame(frame)
window.__ready = true
