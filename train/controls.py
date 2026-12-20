"""Leak checks on the kill-test setting. If any of these scores above chance, the game is giving the answer away.
 A untrained pair; B receiver hears a message scrambled across rounds during play; C reward replaced by coin flips;
 D independent re-implementation of play: sampled line-ups, shuffled candidate order, explicit per-object loop."""
import sys, json, numpy as np, torch
sys.path.insert(0, 'train')
import game
from game import *
torch.set_num_threads(2)
out = {}
c = Cfg(ns=3, nc=3, K=3, seeds=10, steps=4000, heldout=0)
o = train(c); t = o['trace']
out['curve_seed_mean'] = [[int(s), round(float(a), 3), round(float(p), 3)] for s, a, p in zip(t['step'], t['train'].mean(1), t['played'].mean(1))][::12]
out['A_untrained'] = t['train'][0].tolist()
P = {k: torch.tensor(v) for k, v in o['P'].items()}
def play(i, scramble, n=3000, rng=np.random.default_rng(1)):
    X = features(3, 3).numpy(); p = {k: v[i].numpy() for k, v in P.items()}; ok = 0
    for _ in range(n):
        line = rng.permutation(9)[:3]; where = rng.integers(3); tgt = line[where]
        src = rng.integers(9) if scramble else tgt                    # scrambled: message about an unrelated object
        h = np.tanh(X[src] @ p['s1'] + p['s1b'][0]); lg = (h @ p['s2'] + p['s2b'][0]).reshape(2, 10)
        m = np.eye(10)[lg.argmax(1)].ravel()
        u = np.tanh(m @ p['r1'] + p['r1b'][0]) @ p['r2'] + p['r2b'][0]
        s = [np.tanh(X[q] @ p['o1'] + p['o1b'][0]) @ p['o2'] @ u + p['o2b'][0] @ u for q in line]
        ok += int(np.argmax(s) == where)
    return ok / n
out['D_independent_play'] = [play(i, False) for i in range(3)]
out['B_scrambled_message'] = [play(i, True) for i in range(3)]
# C: same training loop, reward is a coin with the chance-level rate
src = open('train/game.py').read().replace("R = (pick == 0).float()\n                adv", "R = (torch.rand(S, B, generator=gen) < 1 / K).float()\n                adv")
assert 'torch.rand(S, B, generator=gen) < 1' in src
ns = {}; exec(compile(src, 'game_coin', 'exec'), ns)
oc = ns['train'](ns['Cfg'](ns=3, nc=3, K=3, seeds=10, steps=4000, heldout=0))
out['C_coin_flip_reward'] = oc['final']['train'].round(3).tolist()
out['chance'] = 1 / 3
json.dump(out, open('traces/controls.json', 'w'), indent=1); print(json.dumps(out))
