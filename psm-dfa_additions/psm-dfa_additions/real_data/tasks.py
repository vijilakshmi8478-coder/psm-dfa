# tasks.py - regenerates the Tomita / random-DFA training samples exactly as standard_benchmarks.py
# (same seeds), optionally with more seeds.  gen_tasks(nseeds) -> list of dict(name, pos, neg, test)
import random
from itertools import product
import standard_benchmarks as sb

def gen_tasks(nseeds=10, test_len=12):
    out = []
    def add(name, rule, seed, lo, hi, exhaustive=False):
        rng = random.Random(seed)
        smp = sb.sample(rule, rng, lo, hi, exhaustive)
        if smp is None: return False
        pos, neg = smp; train = set(pos) | set(neg)
        test = [(s, rule(s)) for L in range(1, test_len + 1) for s in map("".join, product("ab", repeat=L)) if s not in train]
        out.append(dict(name=name, seed=seed, pos=pos, neg=neg, test=test)); return True
    for name, rule in sb.TOMITA.items():
        for s in range(nseeds):
            add(name.split(" ")[0], rule, 1000 + s, 1, 14, True)
    for n in sb.RANDOM_DFA_SIZES:
        made = 0; seed = 0
        while made < nseeds and seed < 5000:
            rng = random.Random(5000 * n + seed); seed += 1
            dfa = sb.random_dfa(n, rng); k = sb.minimal_size(dfa)
            if k < n - 1 or k > n: continue
            if len({sb.dfa_accepts(dfa, "".join(s)) for L in range(1, 9) for s in product("ab", repeat=L)}) < 2: continue
            if add(f"RandomDFA n={n}", lambda s, d=dfa: sb.dfa_accepts(d, s), 9000 * n + seed, 1, n + 6): made += 1
    return out

def bacc(accepts, test):
    tp = fn = tn = fp = 0
    for s, y in test:
        a = accepts(s)
        if y: tp += a; fn += (not a)
        else: tn += (not a); fp += a
    return 100 * 0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))
