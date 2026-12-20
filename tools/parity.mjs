// node tools/parity.mjs : browser forward pass against Python, every object, every possible message, both shown pairs
import { readFileSync, writeFileSync } from 'node:fs'
import { speak, scores, listen } from '../core/nets.js'
const W = JSON.parse(readFileSync('web/assets/weights.json')), P = JSON.parse(readFileSync('traces/parity.json'))
const all = Array.from({ length: 25 }, (_, i) => i), out = {}
for (const k of ['clear', 'mess']) {
  let bad = 0, badPick = 0, worst = 0, n = 0
  all.forEach((o) => { if (speak(W[k], o).join() !== P[k].messages[o].join()) bad++ })
  P[k].scores.forEach((row, q) => { const m = [Math.floor(q / 10), q % 10], s = scores(W[k], m, all); s.forEach((v, i) => { worst = Math.max(worst, Math.abs(v - row[i])); n++ }); if (listen(W[k], m, all) !== row.indexOf(Math.max(...row))) badPick++ })
  out[k] = { objects: 25, message_mismatches: bad, messages_heard: 100, pick_mismatches: badPick, scores_compared: n, worst_score_difference: +worst.toFixed(6) }
}
writeFileSync('traces/parity_result.json', JSON.stringify(out, null, 1)); console.log(out)
if (Object.values(out).some((r) => r.message_mismatches || r.pick_mismatches)) process.exit(1)
