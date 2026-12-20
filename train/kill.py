"""Kill test: 3x3 objects, 2 distractors, all 9 objects trained. Does trained-object accuracy pass 90% in 20 minutes?"""
import sys, json, torch
sys.path.insert(0, 'train')
from game import Cfg, train
torch.set_num_threads(2)
res = []
for mode in ('reinforce', 'gumbel'):
    c = Cfg(ns=3, nc=3, V=10, L=2, K=3, seeds=10, steps=4000, mode=mode, heldout=0)
    o = train(c, time_limit=1200)
    t = o['trace']; tr = t['train']
    first = [next((int(s) for s, a in zip(t['step'], tr[:, i]) if a > .9), None) for i in range(10)]
    r = dict(mode=mode, seeds=10, steps=c.steps, wall_s=o['wall_s'], rounds_per_step=c.B, final_acc=o['final']['train'].round(4).tolist(),
             n_pass=int((o['final']['train'] > .9).sum()), step_first_over_90=first)
    res.append(r); print(json.dumps(r))
json.dump(res, open('traces/kill.json', 'w'), indent=1)
