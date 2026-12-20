"""Signalling game, many independent seeds trained side by side (a leading "seed" axis on every weight).

Sender:   sees one object (one-hot shape + one-hot colour) -> one hidden layer -> one softmax per message position.
Receiver: sees the message (one-hot per position) -> hidden -> vector; embeds each object of the line-up the same
          way -> vector; picks by a softmax over dot products.
Learning: REINFORCE. Both networks get the same number after each round: 1 if the pick was right, 0 if not.
          No gradient passes from one network to the other. (mode='gumbel' is the differentiable alternative.)
Seeds share no weights, no optimiser state (Adam is element-wise) and no random draws beyond the one generator.
"""
import math, time
from itertools import combinations
import numpy as np
import torch


class Cfg:
    def __init__(s, ns=5, nc=5, V=10, L=2, K=5, seeds=10, seed0=0, steps=20000, B=64, hid=64, d=32, lr=2e-3,
                 ent_s=0.05, ent_r=0.02, ent_end=0.2, mode='reinforce', heldout=0.2, tau=1.0):
        s.__dict__.update({k: v for k, v in locals().items() if k != 's'})

    @property
    def N(s):
        return s.ns * s.nc

    def asdict(s):
        return dict(s.__dict__)


def split(ns, nc, frac, seed):
    """Held-out cells for one seed: round(frac*N) pairs, spread so no shape or colour loses more than its fair share."""
    rng = np.random.default_rng(10_000 + seed)
    n = int(round(frac * ns * nc))
    held = []
    while len(held) < n:  # successive partial permutations: each row/column is hit at most once per pass
        rows, cols = rng.permutation(ns), rng.permutation(nc)
        for r, c in zip(rows, cols):
            o = int(r * nc + c)
            if o not in held and len(held) < n:
                held.append(o)
    return sorted(held)


def features(ns, nc):
    X = torch.zeros(ns * nc, ns + nc)
    for o in range(ns * nc):
        X[o, o // nc] = 1
        X[o, ns + o % nc] = 1
    return X


def init(cfg, gen):
    S, H, D, F, M = cfg.seeds, cfg.hid, cfg.d, cfg.ns + cfg.nc, cfg.L * cfg.V

    def w(i, o):
        return (torch.randn(S, i, o, generator=gen) / math.sqrt(i)).requires_grad_()

    def b(o):
        return torch.zeros(S, 1, o, requires_grad=True)
    P = dict(s1=w(F, H), s1b=b(H), s2=w(H, M), s2b=b(M),
             r1=w(M, H), r1b=b(H), r2=w(H, D), r2b=b(D), o1=w(F, H), o1b=b(H), o2=w(H, D), o2b=b(D))
    with torch.no_grad():
        P['s1'] *= math.sqrt(F / 2); P['o1'] *= math.sqrt(F / 2); P['r1'] *= math.sqrt(M / cfg.L)  # two-hot / L-hot inputs
    return P


def sender(P, X, cfg):
    h = torch.tanh(X @ P['s1'] + P['s1b'])
    return (h @ P['s2'] + P['s2b']).view(cfg.seeds, -1, cfg.L, cfg.V)


def listen(P, M):
    return torch.tanh(M @ P['r1'] + P['r1b']) @ P['r2'] + P['r2b']


def look(P, X):
    return torch.tanh(X @ P['o1'] + P['o1b']) @ P['o2'] + P['o2b']


def onehot(msg, V):
    return torch.nn.functional.one_hot(msg, V).float().flatten(-2)


@torch.no_grad()
def evaluate(P, X, cfg, train_mask):
    """Greedy play, exact: P(target out-scores K-1 distractors) over every possible line-up drawn from ALL objects."""
    N, K = cfg.N, cfg.K
    msg = sender(P, X, cfg).argmax(-1)                            # S,N,L
    sc = listen(P, onehot(msg, cfg.V)) @ look(P, X).transpose(1, 2)  # S,N(target),N(candidate)
    tgt = torch.diagonal(sc, dim1=1, dim2=2).unsqueeze(-1)
    beat = (sc < tgt).sum(-1)                                     # objects that score below the target
    table = torch.tensor([math.comb(k, K - 1) / math.comb(N - 1, K - 1) for k in range(N)])
    acc = table[beat]                                             # S,N
    full = (beat == N - 1).float()                                # picks it out of the whole grid
    tr = train_mask.float()
    te = 1 - tr
    m = lambda a, w: (a * w).sum(1) / w.sum(1).clamp(min=1)
    return dict(msg=msg, acc=acc, full=full, scores=sc, train=m(acc, tr), held=m(acc, te),
                train_full=m(full, tr), held_full=m(full, te))


def log_steps(total, n=160):
    a = np.unique(np.round(np.concatenate([[0], np.geomspace(5, total, n)])).astype(int))
    return set(a.tolist()) | {total}


def train(cfg, log=print, rounds_per_log=3, time_limit=None):
    torch.manual_seed(cfg.seed0)
    gen = torch.Generator().manual_seed(777_000 + cfg.seed0)
    X = features(cfg.ns, cfg.nc)
    S, B, N, K, L, V = cfg.seeds, cfg.B, cfg.N, cfg.K, cfg.L, cfg.V
    held = [split(cfg.ns, cfg.nc, cfg.heldout, cfg.seed0 + i) if cfg.heldout else [] for i in range(S)]
    mask = torch.ones(S, N, dtype=torch.bool)
    for i, h in enumerate(held):
        mask[i, h] = False
    P = init(cfg, gen)
    log_gen = torch.Generator().manual_seed(999_000 + cfg.seed0)   # logging only: never touches the training draws
    opt = torch.optim.Adam(P.values(), lr=cfg.lr, foreach=True)
    base = torch.full((S, 1), 1.0 / K)
    want = log_steps(cfg.steps)
    tr = dict(step=[], train=[], held=[], played=[], train_full=[], held_full=[], msg=[], rounds=[], said=[], repeat=[])
    played = torch.full((S,), 1.0 / K)
    w = mask.float()
    t0 = time.time()
    for step in range(cfg.steps + 1):
        if step in want:
            e = evaluate(P, X, cfg, mask)
            tr['step'].append(step)
            for k in ('train', 'held', 'train_full', 'held_full'):
                tr[k].append(e[k].numpy().round(4))
            tr['played'].append(played.numpy().round(4).copy())
            tr['msg'].append(e['msg'].numpy().astype(np.int8))
            with torch.no_grad():                        # what the sender actually says (it samples), 4 tries per object
                p = sender(P, X, cfg).softmax(-1)
                u = -torch.log(-torch.log(torch.rand(4, *p.shape, generator=log_gen).clamp(1e-9, 1 - 1e-7)))
                tr['said'].append((p.log() + u).argmax(-1).permute(1, 2, 0, 3).numpy().astype(np.int8))
                tr['repeat'].append((p ** 2).sum(-1).prod(-1).numpy().astype(np.float32))   # exact chance of the same message twice
        if step == cfg.steps:
            break
        # ---- one batch of rounds, per seed
        tgt = torch.multinomial(w, B, replacement=True, generator=gen)          # S,B
        r = torch.rand(S, B, N, generator=gen).masked_fill(~mask[:, None, :], -1)
        r.scatter_(2, tgt[..., None], 2.0)
        cand = r.topk(K, dim=2).indices                                          # target is column 0; order is never shown
        lg = sender(P, X, cfg)                                                   # S,N,L,V
        lp_all = lg.log_softmax(-1)
        lp = lp_all.gather(1, tgt[..., None, None].expand(S, B, L, V))
        obj = look(P, X)
        frac = step / cfg.steps
        anneal = 1 + (cfg.ent_end - 1) * frac
        if cfg.mode == 'reinforce':
            with torch.no_grad():
                g = -torch.log(-torch.log(torch.rand(S, B, L, V, generator=gen).clamp(1e-9, 1 - 1e-7)))
                msg = (lp + g).argmax(-1)
            sc = (listen(P, onehot(msg, V)) @ obj.transpose(1, 2)).gather(2, cand)
            lr_ = sc.log_softmax(-1)
            with torch.no_grad():
                g2 = -torch.log(-torch.log(torch.rand(S, B, K, generator=gen).clamp(1e-9, 1 - 1e-7)))
                pick = (lr_ + g2).argmax(-1)
                R = (pick == 0).float()
                adv = R - base
            lps = lp.gather(3, msg[..., None]).squeeze(-1).sum(-1)
            lpr = lr_.gather(2, pick[..., None]).squeeze(-1)
            Hs = -(lp.exp() * lp).sum(-1).sum(-1)
            Hr = -(lr_.exp() * lr_).sum(-1)
            loss = -(adv * lps + adv * lpr + anneal * (cfg.ent_s * Hs + cfg.ent_r * Hr)).mean(1).sum()
        else:
            g = -torch.log(-torch.log(torch.rand(S, B, L, V, generator=gen).clamp(1e-9, 1 - 1e-7)))
            y = ((lp + g) / cfg.tau).softmax(-1)
            msg = y.argmax(-1)
            hard = torch.nn.functional.one_hot(msg, V).float() - y.detach() + y
            sc = (listen(P, hard.flatten(-2)) @ obj.transpose(1, 2)).gather(2, cand)
            lr_ = sc.log_softmax(-1)
            pick = lr_.argmax(-1)
            R = (pick == 0).float()
            loss = -lr_[..., 0].mean(1).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            base = 0.95 * base + 0.05 * R.mean(1, keepdim=True)
            played = 0.95 * played + 0.05 * R.mean(1)
            if step in want:  # the first few real rounds of this batch: target, message sent, line-up, pick
                q = rounds_per_log
                # shuffle the stored line-up (target position is not information the receiver has)
                perm = torch.rand(S, q, K, generator=gen).argsort(-1)
                c = cand[:, :q].gather(2, perm)
                p = cand[:, :q].gather(2, pick[:, :q, None]).squeeze(-1)
                tr['rounds'].append(torch.cat([tgt[:, :q, None], p[..., None], msg[:, :q], c], -1).numpy().astype(np.int8))
        if time_limit and time.time() - t0 > time_limit:
            log(f'time limit at step {step}')
            want.add(step + 1)
            cfg.steps = step + 1
    e = evaluate(P, X, cfg, mask)
    out = dict(cfg=cfg.asdict(), held=held, wall_s=round(time.time() - t0, 1),
               final={k: v.numpy() for k, v in e.items()}, P={k: v.detach().numpy().astype(np.float32) for k, v in P.items()},
               trace={k: np.stack(v) if k != 'step' else np.array(v) for k, v in tr.items()})
    return out
