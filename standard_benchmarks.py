# standard_benchmarks.py
# Standard grammatical-inference benchmarks, run with the same five methods as run_experiments.py:
#   (1) the seven Tomita languages (Tomita, 1982), alphabet {a,b} with a=0, b=1
#   (2) Abbadingo-style random target DFAs (random transitions and labels), several sizes
# Each setting is repeated over SEEDS random training samples. Output: standard_results.csv
# and standard_summary.csv (mean, SD and 95% CI per method). Run: python standard_benchmarks.py
import csv, itertools, math, random, statistics, time
from itertools import groupby, product
try:
    from run_experiments import METHODS, timed, metrics
except ImportError:                       # file may be named "run_experiments (1).py"
    import importlib.util, os
    _p = "run_experiments (1).py"
    _spec = importlib.util.spec_from_file_location("run_experiments", _p)
    _m = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_m)
    METHODS, timed, metrics = _m.METHODS, _m.timed, _m.metrics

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

def ci95(x):
    if len(x) < 2: return 0.0
    from scipy.stats import t
    return t.ppf(0.975, len(x) - 1) * statistics.stdev(x) / math.sqrt(len(x))

def run_setting(name, rule, rng_seed, lo, hi, target_size, rows, exhaustive=False):
    rng = random.Random(rng_seed)
    smp = sample(rule, rng, lo, hi, exhaustive)
    if smp is None:
        return False
    pos, neg = smp
    train = set(pos) | set(neg)
    test = [(s, rule(s)) for L in range(1, TEST_LEN + 1)
            for s in map("".join, product("ab", repeat=L)) if s not in train]
    for m, fn in METHODS.items():
        out, sec = timed(fn, pos, neg)
        states, merges, accepts = out
        acc, bacc, f1 = metrics(accepts, test)
        rows.append([name, rng_seed, target_size, m, states, merges, round(sec, 5),
                     round(acc * 100, 2), round(bacc * 100, 2), round(f1, 4)])
    return True

def main():
    rows = []
    for name, rule in TOMITA.items():
        ok = 0
        for seed in SEEDS:
            ok += run_setting(name, rule, 1000 + seed, 1, 14, 0, rows, exhaustive=True)
        print(name, "seeds run:", ok, flush=True)
    for n in RANDOM_DFA_SIZES:
        made = 0; seed = 0
        while made < len(SEEDS) and seed < 500:
            rng = random.Random(5000 * n + seed); seed += 1
            dfa = random_dfa(n, rng)
            k = minimal_size(dfa)
            if k < n - 1 or k > n:          # keep targets whose minimal size is close to n
                continue
            labels = {dfa_accepts(dfa, "".join(s)) for L in range(1, 9)
                      for s in product("ab", repeat=L)}
            if len(labels) < 2:
                continue
            if run_setting(f"RandomDFA n={n}", lambda s, d=dfa: dfa_accepts(d, s),
                           9000 * n + seed, 1, n + 6, k, rows):
                made += 1
        print(f"RandomDFA n={n}: targets run:", made, flush=True)

    with open("standard_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Benchmark", "Seed", "Target States", "Method", "Final States", "Accepted Merges",
                    "Time (s)", "Held-out Acc (%)", "Held-out Balanced Acc (%)", "Held-out F1"])
        w.writerows(rows)

    # summary per benchmark and method
    groups = {}
    for r in rows:
        groups.setdefault((r[0], r[3]), []).append(r)
    with open("standard_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Benchmark", "Method", "Runs", "Mean States", "SD States", "Mean Bal Acc (%)",
                    "SD Bal Acc", "95% CI Bal Acc", "Mean F1", "Median Time (s)"])
        for (b, m), rs in groups.items():
            st = [r[4] for r in rs]; ba = [r[8] for r in rs]; f1 = [r[9] for r in rs]
            w.writerow([b, m, len(rs), round(statistics.mean(st), 2),
                        round(statistics.stdev(st), 2) if len(st) > 1 else 0,
                        round(statistics.mean(ba), 2),
                        round(statistics.stdev(ba), 2) if len(ba) > 1 else 0,
                        round(ci95(ba), 2), round(statistics.mean(f1), 4),
                        round(statistics.median(r[6] for r in rs), 5)])
    print("Wrote standard_results.csv and standard_summary.csv")

if __name__ == "__main__":
    main()
