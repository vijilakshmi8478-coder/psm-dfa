# standard_benchmarks.py (trimmed: only the benchmark definitions needed by tasks.py)
# standard_benchmarks.py
# Standard grammatical-inference benchmarks, run with the same five methods as run_experiments.py:
#   (1) the seven Tomita languages (Tomita, 1982), alphabet {a,b} with a=0, b=1
#   (2) Abbadingo-style random target DFAs (random transitions and labels), several sizes
# Each setting is repeated over SEEDS random training samples. Output: standard_results.csv
# and standard_summary.csv (mean, SD and 95% CI per method). Run: python standard_benchmarks.py
import csv, itertools, math, random, statistics, time
from itertools import groupby, product
SEEDS = list(range(10))      # 10 random training samples per setting
TEST_LEN = 12                # held-out: all strings of length 1..12 not in training
N_POS, N_NEG = 30, 30        # same sample size as the earlier synthetic benchmarks

# ---------- Tomita languages over {a,b}, a = 0 and b = 1 ----------
def runs(s):
    return [(c, len(list(g))) for c, g in groupby(s)]

def tomita3(s):
    r = runs(s)           # reject if an odd run of 1s (b) is directly followed by an odd run of 0s (a)
    return not any(c1 == "b" and n1 % 2 == 1 and c2 == "a" and n2 % 2 == 1
                   for (c1, n1), (c2, n2) in zip(r, r[1:]))

def _t7(s):
    # strip a* b* a* b*
    i = 0
    for ch in "abab":
        while i < len(s) and s[i] == ch: i += 1
    return i == len(s)

TOMITA = {
    "Tomita1 (1*)":                 lambda s: set(s) <= {"b"},
    "Tomita2 ((10)*)":              lambda s: len(s) % 2 == 0 and s == "ba" * (len(s) // 2),
    "Tomita3":                      tomita3,
    "Tomita4 (no 000)":             lambda s: "aaa" not in s,
    "Tomita5 (even 0s, even 1s)":   lambda s: s.count("a") % 2 == 0 and s.count("b") % 2 == 0,
    "Tomita6 (#0-#1 mod 3 = 0)":    lambda s: (s.count("a") - s.count("b")) % 3 == 0,
    "Tomita7 (0*1*0*1*)":           _t7,
}

# ---------- Abbadingo-style random target DFA ----------
def random_dfa(n, rng):
    trans = [[rng.randrange(n) for _ in "ab"] for _ in range(n)]
    acc = [rng.random() < 0.5 for _ in range(n)]
    return trans, acc

def dfa_accepts(dfa, s):
    trans, acc = dfa
    q = 0
    for ch in s:
        q = trans[q][0 if ch == "a" else 1]
    return acc[q]

def minimal_size(dfa):
    trans, acc = dfa
    n = len(trans)
    seen, stack = {0}, [0]
    while stack:                                  # reachable states
        q = stack.pop()
        for t in trans[q]:
            if t not in seen: seen.add(t); stack.append(t)
    states = sorted(seen)
    part = {q: int(acc[q]) for q in states}
    while True:                                   # partition refinement
        sig = {q: (part[q], part[trans[q][0]], part[trans[q][1]]) for q in states}
        ids = {}
        new = {q: ids.setdefault(sig[q], len(ids)) for q in states}
        if len(set(new.values())) == len(set(part.values())):
            return len(set(new.values()))
        part = new

RANDOM_DFA_SIZES = [4, 8, 12]

def sample(rule, rng, lo, hi, exhaustive=False, tries=200000):
    """Draw a labelled training sample. With exhaustive=True every string of length lo..hi is
    enumerated first (needed for languages with few short positives, e.g. Tomita 1 and 2); the
    sample then holds min(N_POS, #positives) strings of each class."""
    if exhaustive:
        allp, alln = [], []
        for L in range(lo, hi + 1):
            for t in product("ab", repeat=L):
                s = "".join(t)
                (allp if rule(s) else alln).append(s)
        # keep half of the positives unseen so the held-out test still contains positives
        # (Tomita 1 and 2 have only one string per length, so all of them would otherwise be in training)
        k = min(N_POS, N_NEG, len(allp) // 2, len(alln))
        if k < 3:
            return None
        return sorted(rng.sample(allp, k)), sorted(rng.sample(alln, k))
    pos, neg = set(), set()
    for _ in range(tries):
        L = rng.randint(lo, hi)
        s = "".join(rng.choice("ab") for _ in range(L))
        (pos if rule(s) else neg).add(s)
        if len(pos) >= N_POS and len(neg) >= N_NEG:
            break
    if len(pos) < N_POS or len(neg) < N_NEG:
        return None
    return sorted(rng.sample(sorted(pos), N_POS)), sorted(rng.sample(sorted(neg), N_NEG))

