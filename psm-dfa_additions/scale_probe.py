# scale_probe.py - Abbadingo-style random target DFA (binary alphabet) and labelled strings. Self-contained.
import random, math
def random_dfa(n, rng):
    return [[rng.randrange(n) for _ in "ab"] for _ in range(n)], [rng.random() < 0.5 for _ in range(n)]
def dfa_accepts(dfa, s):
    trans, acc = dfa; q = 0
    for ch in s: q = trans[q][0 if ch == "a" else 1]
    return acc[q]
def minimal_size(dfa):
    trans, acc = dfa; n = len(trans); seen, stack = {0}, [0]
    while stack:
        q = stack.pop()
        for t in trans[q]:
            if t not in seen: seen.add(t); stack.append(t)
    states = sorted(seen); part = {q: int(acc[q]) for q in states}
    while True:
        sig = {q: (part[q], part[trans[q][0]], part[trans[q][1]]) for q in states}
        ids = {}; new = {q: ids.setdefault(sig[q], len(ids)) for q in states}
        if len(set(new.values())) == len(set(part.values())): return len(set(new.values()))
        part = new
def bacc(accepts, test):
    tp = fn = tn = fp = 0
    for s, y in test:
        a = accepts(s)
        if y: tp += a; fn += (not a)
        else: tn += (not a); fp += a
    return 100 * 0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))
def make(n, ntrain, seed, Lmax=None):
    rng = random.Random(seed)
    while True:
        dfa = random_dfa(n, rng)
        if minimal_size(dfa) >= n - 1: break
    Lmax = Lmax or 2 * max(4, int(2 * math.log2(n))) + 3
    def draw(k, excl=()):
        out = set()
        while len(out) < k:
            L = rng.randint(1, Lmax); s = "".join(rng.choice("ab") for _ in range(L))
            if s not in excl: out.add(s)
        return sorted(out)
    tr = draw(ntrain); te = draw(3000, set(tr)); lab = lambda s: dfa_accepts(dfa, s)
    return dict(pos=[s for s in tr if lab(s)], neg=[s for s in tr if not lab(s)], test=[(s, lab(s)) for s in te], Lmax=Lmax)
