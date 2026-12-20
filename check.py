"""python check.py  -> recompute the headline numbers from the shipped files (no training, no torch, about 5 s).

1. The 100 trained pairs of the headline setting (traces/seeds/g5_V10_L2.json.gz): accuracy on trained and never-seen objects,
   the whole-grid test, and how many codes are readable.
2. The half-understanding baseline, worked out exactly.
3. The two pairs shipped as weights (web/assets/weights.json, the ones the browser page runs): their forward pass is re-run here
   in numpy and every message and every exact accuracy must match the training log.
Pass a runs/*.pkl from train/sweep.py to score your own pairs the same way:  python check.py runs/g5_V10_L2.pkl
"""
import gzip, json, math, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'train'))
from analyse import read_code
from baseline import one_part

K, N = 5, 25
WIN = np.array([math.comb(k, K - 1) / math.comb(N - 1, K - 1) for k in range(N)])   # beats k of the 24 others -> wins that share of line-ups


def report(held, acc, messages, label):
    """held: list of held-out object lists; acc: pairs x 25 exact line-up accuracy (0..1); messages: pairs x 25 x 2."""
    S = len(held)
    tr = np.ones((S, N), bool)
    for i, h in enumerate(held): tr[i, h] = False
    a, w = np.float32(acc), np.float32(tr)                         # per pair in float32, as training computed it, then averaged
    trained = np.float64((a * w).sum(1) / w.sum(1))                # (the trained mean is a tie at 99.45: float32 puts it at 99.4)
    unseen = np.float64((a * (1 - w)).sum(1) / (1 - w).sum(1))
    grid = ((np.asarray(acc, float) > 1 - 1e-6) & ~tr).sum() / (~tr).sum()          # 100% of line-ups <=> picked out of all 25
    codes = [read_code(np.asarray(m), 10, 5, 5) for m in messages]
    base = one_part(5, K)
    print(f'\n{label}: n = {S} pairs, 5 shapes x 5 colours, 10 signals, 2 per message, pick 1 of {K}')
    print(f'  trained objects                      {100 * trained.mean():5.1f}%')
    print(f'  never-seen shape-colour pairs        {100 * unseen.mean():5.1f}%   (guessing 20%, half-understanding {100 * base:.1f}%)')
    print(f'    spread over pairs                  lowest {100 * unseen.min():.1f}%, median {100 * np.median(unseen):.1f}%, highest {100 * unseen.max():.1f}%')
    print(f'    pairs at or below half-understanding  {int((unseen <= base + 1e-6).sum())} of {S}')
    print(f'  never-seen, picked out of all 25     {100 * grid:5.1f}%   (guessing 4%)')
    print(f'  readable codes (synonyms allowed)    {sum(bool(c["loose"]) for c in codes)} of {S}')
    print(f'  perfectly clean codes                {sum(bool(c["clean"]) for c in codes)} of {S}')
    return unseen


def shipped_from_trace():
    with gzip.open('traces/seeds/g5_V10_L2.json.gz') as z:
        seeds = json.load(z)['seeds']
    steps = 100 * WIN                                    # the trace rounds accuracy to 0.1%: snap back to the exact value
    acc = np.array([[min(steps, key=lambda v: abs(v - a)) / 100 for a in s['object_accuracy']] for s in seeds])
    return seeds, acc


def forward(w):
    """Exact accuracy of one shipped pair, straight from its weights (same maths as train/game.py and core/nets.js)."""
    p = {k: np.asarray(v, float) for k, v in w.items() if k != 'seed'}
    X = np.zeros((N, 10)); X[np.arange(N), np.arange(N) // 5] = 1; X[np.arange(N), 5 + np.arange(N) % 5] = 1
    msg = (np.tanh(X @ p['s1'] + p['s1b'][0]) @ p['s2'] + p['s2b'][0]).reshape(N, 2, 10).argmax(-1)
    M = np.zeros((N, 20)); M[np.arange(N), msg[:, 0]] = 1; M[np.arange(N), 10 + msg[:, 1]] = 1
    hear = np.tanh(M @ p['r1'] + p['r1b'][0]) @ p['r2'] + p['r2b'][0]
    see = np.tanh(X @ p['o1'] + p['o1b'][0]) @ p['o2'] + p['o2b'][0]
    sc = hear @ see.T
    return msg, WIN[(sc < np.diag(sc)[:, None]).sum(1)]


def check_shipped(seeds, acc):
    W = json.load(open('web/assets/weights.json'))
    ok = True
    print('\nThe two pairs in the browser page, re-run from web/assets/weights.json:')
    for k, label in (('clear', 'clearest code'), ('mess', 'messiest code')):
        i = W[k]['seed']; msg, a = forward(W[k])
        same_msg = (msg == np.array(seeds[i]['messages'])).all()
        same_acc = np.allclose(a, acc[i], atol=1e-6)
        h = seeds[i]['held']
        print(f'  pair {i:3d} ({label}): never-seen {100 * a[h].mean():.1f}%, trained {100 * np.delete(a, h).mean():.1f}%'
              f'  | messages match the log: {same_msg}, accuracies match: {same_acc}')
        ok &= bool(same_msg and same_acc)
    return ok


if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    if len(sys.argv) > 1:
        o = pickle.load(open(sys.argv[1], 'rb')); c = o['cfg']
        if (c['ns'], c['nc'], c['V'], c['L'], c['K']) != (5, 5, 10, 2, 5): sys.exit('check.py scores the 5x5, 10-signal, length-2 setting')
        report(o['held'], o['final']['acc'], o['final']['msg'].astype(int), sys.argv[1])
        sys.exit(0)
    seeds, acc = shipped_from_trace()
    unseen = report([s['held'] for s in seeds], acc, [s['messages'] for s in seeds], 'Shipped run')
    ok = check_shipped(seeds, acc)
    F = json.load(open('FINDINGS.json'))
    ok &= abs(100 * unseen.mean() - F['held_pct']) < 0.05
    print('\nPASS: matches FINDINGS.md' if ok else '\nFAIL: something does not match'); sys.exit(0 if ok else 1)
