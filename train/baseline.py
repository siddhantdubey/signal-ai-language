"""The half-understanding baseline: a listener that gets ONE part of the object right (only its shape, or only its colour) and guesses
among the choices that match. Worked out three ways, plus facts about the held-out sets. No training.
python train/baseline.py -> traces/baseline.json"""
import gzip, json, math, random
from itertools import combinations


def one_part(side=5, lineup=5):
    """Exact: k of the distractors share the known part, each such line-up is won with chance 1 / (1 + k)."""
    same, other, d = side - 1, side * side - side, lineup - 1
    return sum(math.comb(same, k) * math.comb(other, d - k) / (1 + k) for k in range(d + 1)) / math.comb(side * side - 1, d)


def held_sets(held):
    """How many different held-out sets there are, and whether each takes one object from every shape and every colour."""
    return dict(sets=len(held), distinct=len({tuple(sorted(h)) for h in held}),
                one_per_shape_and_colour=all(sorted(o // 5 for o in h) == sorted(o % 5 for o in h) == list(range(5)) for h in held))


if __name__ == '__main__':
    target, known = 7, {'shape': lambda o: o // 5, 'colour': lambda o: o % 5}
    lines, rng, n = list(combinations([o for o in range(25) if o != target], 4)), random.Random(0), 200_000
    listed, played = {}, {}
    for part, f in known.items():                       # every possible line-up, then plain simulated rounds
        listed[part] = sum(1 / (1 + sum(f(o) == f(target) for o in q)) for q in lines) / len(lines)
        wins = 0
        for _ in range(n):
            t = rng.randrange(25); choices = rng.sample([o for o in range(25) if o != t], 4) + [t]
            wins += rng.choice([o for o in choices if f(o) == f(t)]) == t
        played[part] = wins / n
    with gzip.open('traces/seeds/g5_V10_L2.json.gz') as z: seeds = json.load(z)['seeds']
    # an object that beats k of the 24 others wins C(k,4) of the 10,626 line-ups: use that exact value, not the trace's rounded one
    steps = [100 * math.comb(k, 4) / math.comb(24, 4) for k in range(25)]
    exact = lambda s: sum(min(steps, key=lambda v: abs(v - s['object_accuracy'][o])) for o in s['held']) / len(s['held'])
    score, limit = [exact(s) for s in seeds], 100 * one_part()
    assert all(abs(a - s['held_out']) < 0.011 for a, s in zip(score, seeds))
    print('closest pair to the line:', min(score, key=lambda v: abs(v - limit)), 'against', limit)
    out = dict(one_part_formula_pct=round(limit, 2), line_ups=len(lines), one_part_all_line_ups_pct={k: round(100 * v, 2) for k, v in listed.items()},
               simulated_rounds=n, one_part_simulated_pct={k: round(100 * v, 2) for k, v in played.items()},
               pairs=len(score), mean_unseen_pct=round(sum(score) / len(score), 2), pairs_at_or_below_one_part=sum(v <= limit + 1e-6 for v in score), pairs_exactly_on_it=sum(abs(v - limit) < 1e-6 for v in score),
               held_out_sets=held_sets([s['held'] for s in seeds]))
    json.dump(out, open('traces/baseline.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))
