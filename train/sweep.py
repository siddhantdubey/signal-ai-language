"""Train pairs on a laptop CPU. One file per setting in runs/; finished settings are skipped on restart.

  python train/sweep.py --only g5_V10_L2                 # the headline setting: 100 pairs, ~3-5 min on a laptop
  python train/sweep.py --only g5_V10_L2 --seeds 10 --steps 2000   # a quick taste, ~10 s
  python train/sweep.py                                  # all 18 settings (about half an hour)
"""
import sys, os, pickle, time, json, argparse
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from game import Cfg, train

if os.environ.get('OMP_NUM_THREADS'):
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))


def settings():
    yield dict(ns=5, nc=5, V=10, L=2, seeds=100)
    for g in (5, 8):
        for L in (1, 2, 3):
            for V in (5, 10, 25):
                if (g, L, V) != (5, 2, 10): yield dict(ns=g, nc=g, V=V, L=L, seeds=20)


def name(s): return f"g{s['ns']}_V{s['V']}_L{s['L']}"


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='', help='one setting, e.g. g5_V10_L2 (5x5 objects, 10 signals, 2 per message)')
    ap.add_argument('--seeds', type=int, default=0, help='override the number of pairs')
    ap.add_argument('--steps', type=int, default=0, help='override the training steps (64 rounds each)')
    a = ap.parse_args()
    hp = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hp.json')))
    if a.steps: hp['steps'] = a.steps
    os.makedirs('runs', exist_ok=True)
    quick = bool(a.seeds or a.steps)
    for s in settings():
        if a.only and name(s) != a.only: continue
        if a.seeds: s['seeds'] = a.seeds
        f = f"runs/{name(s)}{'_quick' if quick else ''}.pkl"
        if os.path.exists(f): print('exists, skipping', f); continue
        o = train(Cfg(**s, **hp))
        pickle.dump(o, open(f + '.tmp', 'wb')); os.rename(f + '.tmp', f)
        print(name(s), 'pairs', s['seeds'], 'steps', hp['steps'], 'wall', o['wall_s'], 's',
              '| trained objects', f"{100 * o['final']['train'].mean():.1f}%",
              '| never-seen objects', f"{100 * o['final']['held'].mean():.1f}%", '->', f, flush=True)
