"""runs/*.pkl (from train/sweep.py) -> FINDINGS.json, traces/sweep.json, traces/seeds/*.json.gz, web/assets/weights.json, traces/parity.json.
Overwrites the shipped results with yours. Needs at least runs/g5_V10_L2.pkl and traces/kill.json.
Optional: runs/replicate_main.pkl, a second training run of the main setting (rename a copy of a fresh g5_V10_L2.pkl)."""
import sys, json, gzip, pickle, os, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyse import read_code, swap_test, nets
from sweep import settings, name
from baseline import one_part, held_sets

pc = lambda x, d=1: round(100 * float(x), d)
def load(n): return pickle.load(open(f'runs/{n}.pkl', 'rb'))
def stats(x): x = np.asarray(x, float); return dict(mean=pc(x.mean()), sd=pc(x.std(ddof=1)), min=pc(x.min()), median=pc(np.median(x)), max=pc(x.max()))

sweep, MAIN = [], 'g5_V10_L2'
shuf = np.random.default_rng(1)
os.makedirs('traces/seeds', exist_ok=True)
for s in settings():
    n = name(s)
    if not os.path.exists(f'runs/{n}.pkl'): print('missing', n); continue
    o = load(n); c, f, t = o['cfg'], o['final'], o['trace']
    N = c['ns'] * c['nc']; S = c['seeds']
    codes = [read_code(f['msg'][i], c['V'], c['ns'], c['nc']) for i in range(S)]
    row = dict(setting=n, grid=f"{c['ns']}x{c['nc']}", alphabet=c['V'], length=c['L'], seeds=S, held_out_per_seed=len(o['held'][0]),
               trained=stats(f['train']), held=stats(f['held']), trained_whole_grid=stats(f['train_full']), held_whole_grid=stats(f['held_full']),
               possible_messages=c['V'] ** c['L'], distinct_messages_mean=round(float(np.mean([q['distinct'] for q in codes])), 1),
               posdis_mean=round(float(np.mean([q['posdis'] for q in codes])), 3), topsim_mean=round(float(np.mean([q['topsim'] for q in codes])), 3))
    if c['L'] >= 2: row.update(clean_seeds=sum(q['clean'] for q in codes), strict_seeds=sum(q['strict'] for q in codes), loose_seeds=sum(q['loose'] for q in codes),
                                shuffled_readable_pct=pc(np.mean([bool(read_code(f['msg'][j % S][shuf.permutation(N)], c['V'], c['ns'], c['nc'])['loose']) for j in range(200)])))
    if c['L'] == 2:
        sw = [swap_test(o['P'], i, f['msg'][i].astype(int), c['V'], c['ns'], c['nc']) for i in range(S)]
        row['swap'] = dict(pairs_per_seed=sw[0]['n'], mix_pct=pc(np.mean([q['mix'] for q in sw])), original_pct=pc(np.mean([q['same'] for q in sw])),
                           mix_chance_pct=pc(2 / N))
    sweep.append(row)
    per = [dict(seed=c['seed0'] + i, held=o['held'][i], messages=f['msg'][i].tolist(), trained=pc(f['train'][i], 2), held_out=pc(f['held'][i], 2),
                object_accuracy=[pc(a) for a in f['acc'][i]], clean=codes[i].get('clean'), clean_score=codes[i].get('clean_score'), posdis=codes[i]['posdis'], topsim=codes[i]['topsim'],
                swap=(sw[i] if c['L'] == 2 else None), curve=dict(trained=[pc(a) for a in t['train'][:, i]], held_out=[pc(a) for a in t['held'][:, i]], played=[pc(a) for a in t['played'][:, i]]),
                messages_over_time=t['msg'][:, i].tolist(), rounds=t['rounds'][:, i].tolist()) for i in range(S)]
    with gzip.GzipFile(f'traces/seeds/{n}.json.gz', 'wb', mtime=0) as z:
        z.write(json.dumps(dict(config=c, step=t['step'].tolist(), rounds_format='[target, pick, message..., line-up...]', seeds=per), default=lambda v: v.item() if hasattr(v, 'item') else list(v)).encode())
    if n == MAIN: main, mcodes, msw = o, codes, sw
json.dump(sweep, open('traces/sweep.json', 'w'), indent=1, default=lambda v: v.item())

o, c, f, t = main, main['cfg'], main['final'], main['trace']; S = c['seeds']
score = [(q['clean_score'], q['posdis'], -i) for i, q in enumerate(mcodes)]
clear = -max(score)[2]
mess = min((q['clean_score'], q['posdis'], i) for i, q in enumerate(mcodes) if f['train'][i] >= .99)[2]
def dictionary(m, held, sp, cp):
    """What each signal means, voted by the 20 TRAINED objects only, then checked on all 25 (unseen objects get no vote)."""
    out = {}
    for key, p, attr in (('shape', sp, np.arange(25) // 5), ('colour', cp, np.arange(25) % 5)):
        use = [q for q in range(25) if q not in held]; M = np.zeros((10, 5), int); np.add.at(M, (m[use, p], attr[use]), 1)
        d = {int(s): int(M[s].argmax()) for s in range(10) if M[s].sum()}
        out[key + '_map'] = d; out[key + '_fit'] = int(sum(d.get(int(m[q, p])) == attr[q] for q in range(25)))
        out[key + '_fit_unseen'] = int(sum(d.get(int(m[q, p])) == attr[q] for q in held))
    return out
def pack(i):
    q = mcodes[i]; hear, look = nets(o['P'], i); m = f['msg'][i].astype(int)
    sc = hear(m, c['V']) @ look(c['ns'], c['nc']).T
    return dict(seed=i, held=o['held'][i], messages=m.tolist(), pick_whole_grid=sc.argmax(1).tolist(), object_accuracy=[pc(a) for a in f['acc'][i]],
                shape_pos=q['shape_pos'], colour_pos=q['colour_pos'], **dictionary(m, o['held'][i], q['shape_pos'], q['colour_pos']),
                clean_score=pc(q['clean_score']), step=t['step'].tolist(), trained=[pc(a) for a in t['train'][:, i]], held_out=[pc(a) for a in t['held'][:, i]],
                played=[pc(a) for a in t['played'][:, i]], messages_over_time=t['msg'][:, i].tolist(), rounds=t['rounds'][:, i].tolist())
A, B = pack(clear), pack(mess)
keep = ('seed', 'held', 'messages', 'pick_whole_grid', 'object_accuracy', 'shape_pos', 'colour_pos', 'shape_map', 'shape_fit', 'colour_map', 'colour_fit', 'trained', 'held_out', 'rounds')
pairs = dict(step=t['step'].tolist(), mean=dict(trained=[pc(a) for a in t['train'].mean(1)], held_out=[pc(a) for a in t['held'].mean(1)]),
             clear={k: A[k] for k in keep}, mess={k: B[k] for k in keep})
os.makedirs('web/assets', exist_ok=True); json.dump(pairs, open('web/assets/pairs.json', 'w'), separators=(',', ':'), default=lambda v: v.item())
# what kind of mistake: the receiver's pick from the whole grid for every held-out object
pk = f['scores'].argmax(2); H = np.array([(i, h, pk[i, h]) for i in range(S) for h in o['held'][i]])
ss, cc = H[:, 1] // 5 == H[:, 2] // 5, H[:, 1] % 5 == H[:, 2] % 5
parts = dict(n=len(H), both_pct=pc((ss & cc).mean()), shape_only_pct=pc((ss & ~cc).mean()), colour_only_pct=pc((~ss & cc).mean()), neither_pct=pc((~ss & ~cc).mean()), at_least_one_pct=pc((ss | cc).mean()), at_least_one_chance_pct=pc(9 / 25))
# null: the same message tables with messages shuffled between objects
rng = np.random.default_rng(0); nul = [read_code(f['msg'][rng.integers(S)][rng.permutation(25)], c['V'], 5, 5) for _ in range(2000)]
null = dict(n=2000, readable=sum(bool(q['loose']) for q in nul), vote_score_mean=round(float(np.mean([q['vote_score'] for q in nul])), 3), posdis_mean=round(float(np.mean([q['posdis'] for q in nul])), 3), topsim_mean=round(float(np.mean([q['topsim'] for q in nul])), 3))
rd = np.array([bool(q['loose']) for q in mcodes])
# strangers: every sender with every receiver it did not train with, same exact line-up score
win = np.array([math.comb(k, c['K'] - 1) / math.comb(24, c['K'] - 1) for k in range(25)]); X = np.zeros((S, S))
for j in range(S):
    hear, look = nets(o['P'], j); E = look(c['ns'], c['nc']).T
    for i in range(S):
        sc = hear(f['msg'][i].astype(int), c['V']) @ E; X[i, j] = win[(sc < np.diag(sc)[:, None]).sum(1)].mean()
strangers = dict(pairings=S * (S - 1), strangers_pct=pc(X[~np.eye(S, dtype=bool)].mean()), partners_pct=pc(np.diag(X).mean()), objects='all 25')
rep = None
if os.path.exists('runs/replicate_main.pkl'):
    r2 = pickle.load(open('runs/replicate_main.pkl', 'rb')); t2 = r2['trace']; tm = np.ones((S, 25), bool)
    for i, h in enumerate(r2['held']): tm[i, h] = False
    say2 = lambda k: pc(t2['repeat'][k][tm].mean())
    rep = dict(seeds=S, trained_pct=pc(r2['final']['train'].mean()), held_pct=pc(r2['final']['held'].mean()), same_message_twice_start_pct=say2(0), same_message_twice_end_pct=say2(-1),
               usual_message_same_from_half_way_pct=pc((t2['msg'][np.searchsorted(t2['step'], 5000)] == t2['msg'][-1]).all(-1).mean()),
               readable_seeds=sum(bool(read_code(r2['final']['msg'][i], 10, 5, 5)['loose']) for i in range(S)), clean_seeds=sum(bool(read_code(r2['final']['msg'][i], 10, 5, 5)['clean']) for i in range(S)))
m = next(r for r in sweep if r['setting'] == MAIN); cl = np.array([q['clean'] for q in mcodes])
kill = json.load(open('traces/kill.json'))
F = dict(slug='signal-game', chance_pct=pc(1 / c['K']), seeds=S, objects=c['ns'] * c['nc'], alphabet=c['V'], length=c['L'], lineup=c['K'], held_out_objects=len(o['held'][0]), trained_objects=c['ns'] * c['nc'] - len(o['held'][0]),
         rounds_total=c['steps'] * c['B'], trained_pct=m['trained']['mean'], held_pct=m['held']['mean'], held_min_pct=m['held']['min'], held_median_pct=m['held']['median'], held_max_pct=m['held']['max'], held_sd_pct=m['held']['sd'],
         trained_whole_grid_pct=m['trained_whole_grid']['mean'], held_whole_grid_pct=m['held_whole_grid']['mean'], whole_grid_chance_pct=pc(1 / (c['ns'] * c['nc'])),
         seeds_held_100=int((f['held'] > .9999).sum()), seeds_held_at_or_below_chance=int((f['held'] <= 1 / c['K']).sum()),
         one_part_pct=pc(one_part(5, c['K'])), above_one_part_points=round(100 * (float(f['held'].mean()) - one_part(5, c['K'])), 1), seeds_at_or_below_one_part=int((f['held'] <= one_part(5, c['K']) + 1e-6).sum()), held_out_sets=held_sets(o['held']),
         clean_seeds=m['clean_seeds'], clean_seeds_pct=pc(cl.mean()), strict_seeds=m['strict_seeds'], readable_seeds=m['loose_seeds'], unseen_whole_grid=parts, shuffled_null=null, strangers=strangers, held_sem_pct=round(100 * float(f['held'].std(ddof=1)) / math.sqrt(S), 1),
         held_pct_readable_seeds=pc(f['held'][rd].mean()), held_pct_unreadable_seeds=pc(f['held'][~rd].mean()),
         played_end_pct=pc(t['played'][-1].mean()), replicate=rep,
         posdis_mean=m['posdis_mean'], topsim_mean=m['topsim_mean'], swap=m['swap'],
         clear=dict(seed=clear, unseen_right_whole_grid=sum(A['pick_whole_grid'][q] == q for q in A['held']), unseen_missed_whole_grid=[int(q) for q in A['held'] if A['pick_whole_grid'][q] != q], shape_fit=A['shape_fit'], colour_fit=A['colour_fit'], shape_fit_unseen=A['shape_fit_unseen'], colour_fit_unseen=A['colour_fit_unseen'], clean_score_pct=A['clean_score'], held_pct=pc(f['held'][clear]), trained_pct=pc(f['train'][clear])),
         mess=dict(seed=mess, shape_fit=B['shape_fit'], colour_fit=B['colour_fit'], clean_score_pct=B['clean_score'], held_pct=pc(f['held'][mess]), trained_pct=pc(f['train'][mess])),
         kill_test=dict(passed=all(k['n_pass'] == 10 for k in kill[:1]), runs=kill), sweep=sweep,
         provenance=dict(everything='python train/export.py', sweep='python train/sweep.py', kill_test='python train/kill.py', controls='python train/controls.py', one_part_pct='python train/baseline.py'))
json.dump(F, open('FINDINGS.json', 'w'), indent=1, default=lambda v: v.item())
W = {}
for k, i in (('clear', clear), ('mess', mess)): W[k] = dict(seed=int(i), **{n: np.round(v[i], 5).tolist() for n, v in o['P'].items()})
os.makedirs('web/assets', exist_ok=True); json.dump(W, open('web/assets/weights.json', 'w'), separators=(',', ':'))
allm = np.array([[a, b] for a in range(10) for b in range(10)])
par = {}
for k, i in (('clear', clear), ('mess', mess)):
    hear, look = nets(o['P'], i); par[k] = dict(messages=f['msg'][i].tolist(), scores=np.round(hear(allm, c['V']) @ look(c['ns'], c['nc']).T, 5).tolist())
json.dump(par, open('traces/parity.json', 'w'), separators=(',', ':'))
print(json.dumps({k: v for k, v in F.items() if k not in ('sweep', 'kill_test')}, default=lambda v: v.item()))
for r in sweep: print(r['setting'], r['seeds'], 'tr', r['trained']['mean'], 'held', r['held']['mean'], r['held']['min'], r['held']['max'], 'full', r['held_whole_grid']['mean'], 'clean', r.get('clean_seeds'), 'posdis', r['posdis_mean'], 'swap', r.get('swap', {}).get('mix_pct'))
