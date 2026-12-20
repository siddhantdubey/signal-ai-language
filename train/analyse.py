"""Read a code: dictionary, clean/messy verdict, swap test, standard compositionality scores. Pure numpy, per seed."""
import itertools, math
import numpy as np
from scipy.optimize import linear_sum_assignment


def cooc(msg, attr, V, n):                       # msg: N ints, attr: N ints -> V x n counts
    M = np.zeros((V, n), int)
    np.add.at(M, (msg, attr), 1)
    return M


def one_to_one(M):
    r, c = linear_sum_assignment(-M)
    return M[r, c].sum() / M.sum(), {int(a): int(b) for a, b in zip(r, c) if M[a, b] > 0}


def mi(M):
    p = M / M.sum(); a = p.sum(1, keepdims=True); b = p.sum(0, keepdims=True); nz = p > 0
    return float((p[nz] * np.log2(p[nz] / (a @ b)[nz])).sum())


def entropy(x):
    p = np.bincount(x) / len(x); p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def posdis(msg, sh, co, V, ns, nc):              # Chaabouni et al. 2020
    out = []
    for p in range(msg.shape[1]):
        h = entropy(msg[:, p])
        if h < 1e-9: continue
        a, b = mi(cooc(msg[:, p], sh, V, ns)), mi(cooc(msg[:, p], co, V, nc))
        out.append(abs(a - b) / h)
    return float(np.mean(out)) if out else 0.0


def topsim(msg, sh, co):                         # Spearman of message distance vs meaning distance
    from scipy.stats import spearmanr
    i, j = np.triu_indices(len(sh), 1)
    dm = (msg[i] != msg[j]).sum(1); do = (sh[i] != sh[j]).astype(int) + (co[i] != co[j])
    if dm.std() == 0: return 0.0
    return float(spearmanr(dm, do).statistic)


def read_code(msg, V, ns, nc):
    N, L = msg.shape
    sh, co = np.arange(N) // nc, np.arange(N) % nc
    pos = []
    for p in range(L):
        A, B = cooc(msg[:, p], sh, V, ns), cooc(msg[:, p], co, V, nc)
        (sa, sm), (ca, cm) = one_to_one(A), one_to_one(B)
        pos.append(dict(shape=sa, colour=ca, shape_map=sm, colour_map=cm, shape_vote=A.max(1).sum() / N, colour_vote=B.max(1).sum() / N,
                        shape_votes={int(m): int(A[m].argmax()) for m in range(V) if A[m].sum()}, colour_votes={int(m): int(B[m].argmax()) for m in range(V) if B[m].sum()}))
    r = dict(pos=pos, distinct=len({tuple(m) for m in msg.tolist()}), posdis=posdis(msg, sh, co, V, ns, nc), topsim=topsim(msg, sh, co))
    if L >= 2:
        best = max(itertools.permutations(range(L), 2), key=lambda q: min(pos[q[0]]['shape'], pos[q[1]]['colour']))
        r.update(shape_pos=best[0], colour_pos=best[1], clean_score=min(pos[best[0]]['shape'], pos[best[1]]['colour']))
        r['clean'] = r['clean_score'] >= .9; r['strict'] = r['clean_score'] > .999
        lb = max(itertools.permutations(range(L), 2), key=lambda q: min(pos[q[0]]['shape_vote'], pos[q[1]]['colour_vote']))
        r['vote_score'] = min(pos[lb[0]]['shape_vote'], pos[lb[1]]['colour_vote']); r['loose'] = r['vote_score'] >= .9
    return r


def nets(P, i):
    p = {k: v[i].astype(np.float64) for k, v in P.items()}
    def hear(m, V):                              # m: B,L ints -> B,d
        M = np.zeros((len(m), m.shape[1] * V))
        for l in range(m.shape[1]): M[np.arange(len(m)), l * V + m[:, l]] = 1
        return np.tanh(M @ p['r1'] + p['r1b'][0]) @ p['r2'] + p['r2b'][0]
    def look(ns, nc):
        X = np.zeros((ns * nc, ns + nc)); o = np.arange(ns * nc); X[o, o // nc] = 1; X[o, ns + o % nc] = 1
        return np.tanh(X @ p['o1'] + p['o1b'][0]) @ p['o2'] + p['o2b'][0]
    return hear, look


def swap_test(P, i, msg, V, ns, nc):
    hear, look = nets(P, i)
    N = ns * nc; a, b = [q.ravel() for q in np.meshgrid(np.arange(N), np.arange(N), indexing='ij')]
    k = (a // nc != b // nc) & (a % nc != b % nc); a, b = a[k], b[k]
    m = np.stack([msg[a, 0], msg[b, 1]], 1)
    pick = (hear(m, V) @ look(ns, nc).T).argmax(1)
    ab, ba = (a // nc) * nc + b % nc, (b // nc) * nc + a % nc       # A's shape + B's colour, and the reverse
    return dict(n=int(len(a)), mix=float(((pick == ab) | (pick == ba)).mean()), shapeA_colB=float((pick == ab).mean()),
                shapeB_colA=float((pick == ba).mean()), same=float(((pick == a) | (pick == b)).mean()))
