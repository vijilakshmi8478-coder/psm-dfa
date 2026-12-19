# length_study.py - Paper 2 pilot 7: does the string-length distribution of the sample explain the sign of PSM minus EDSM on Tomita languages?
# Python 3.10+, standard library only.   python length_study.py test | python length_study.py
# Targets: Tomita 3-7, 20 fresh seeds (200-219). 60 training strings (30 positive + 30 negative, so class balance is held fixed), noise 0 and 10%.
# Length conditions (strings drawn at random, distinct, until each class has 30):
#   U  uniform over all strings of length 1-14 (length weight 2^L; mostly long)   [merged-study style]
#   E  uniform length on 1-14                                                       [mean length about 7.5]
#   S  short only: uniform length on 1-7
#   G  long only:  uniform length on 8-14
# Learners: RPNI, EDSM-tol and PSM-BF-tol (rho by 70/30 hold-out). Metric: balanced accuracy on all strings of length <= 12 not in training.
# FIXED RULE (written before running): "string length explains it" PASSES only if all four tests hold (Holm over 4, paired Wilcoxon over tasks, p<.05), with gap = PSM-EDSM:
#   at 0% noise and at 10% noise, (i) gap(G) - gap(S) >= 5.0 points, and (ii) gap(U) - gap(E) >= 3.0 points.
import csv, os, sys, time, random, zlib, multiprocessing as mp
from itertools import product
import tasks, fastlearn as F, fasttol as FT
import agree_pilot as A, ens_pilot as E
N = 60; NOISE = [0, 10]; SEEDS = range(200, 220)
COND = {"U": (1, 14, True), "E": (1, 14, False), "S": (1, 7, False), "G": (8, 14, False)}
H = ["Benchmark", "Seed", "Cond", "NoisePct", "Learner", "BalancedAcc", "Status"]
def draw(rule, cond, rng):
    lo, hi, w = COND[cond]; out = {}; cnt = {True: 0, False: 0}; tries = 0
    while (cnt[True] < N // 2 or cnt[False] < N // 2) and tries < 300000:
        tries += 1
        L = rng.choices(range(lo, hi + 1), weights=[2 ** l for l in range(lo, hi + 1)])[0] if w else rng.randint(lo, hi)
        s = "".join(rng.choice("ab") for _ in range(L))
        if s in out: continue
        y = rule(s)
        if cnt[y] < N // 2: out[s] = y; cnt[y] += 1
    return list(out.items()) if cnt[True] >= N // 2 and cnt[False] >= N // 2 else None
def work(job):
    si, seed = job; spec = A.SPECS[si]; rule = spec[1]; out = []
    test_all = [(s, rule(s)) for Lg in range(1, 13) for s in map("".join, product("ab", repeat=Lg))]
    for cond in COND:
        rng = random.Random(zlib.crc32(f"{spec[0]}|{seed}|{cond}".encode())); smp = draw(rule, cond, rng)
        if smp is None: out.append([spec[0], seed, cond, "", "", "", "too few strings"]); continue
        tr = {s for s, _ in smp}; tst = [(s, y) for s, y in test_all if s not in tr]
        for p in NOISE:
            r2 = random.Random(f"{spec[0]}|{seed}|{cond}|{p}"); pos = []; neg = []
            for s, y in smp:
                if r2.random() < p / 100: y = not y
                (pos if y else neg).append(s)
            if not pos or not neg: continue
            for name in ("rpni", "edsm_h", "psm_h"):
                F.DEADLINE[0] = time.time() + 60
                try:
                    hs = zlib.crc32(f"{spec[0]}|{seed}|{cond}|{p}|{name}".encode())
                    if name == "rpni": T, l = F.rpni(pos, neg)
                    elif name == "edsm_h": rho = E.holdout(lambda a, b, r: FT.edsm_tol(a, b, r), pos, neg, hs); T, l = FT.edsm_tol(pos, neg, rho)
                    else: rho = E.holdout(lambda a, b, r: F.psm_bf(a, b, r), pos, neg, hs); T, l = F.psm_bf(pos, neg, rho)
                    out.append([spec[0], seed, cond, p, name, round(tasks.bacc(lambda s: F.accepts(T, l, s), tst), 2), "ok"])
                except TimeoutError: out.append([spec[0], seed, cond, p, name, "", "timeout"])
                finally: F.DEADLINE[0] = None
    return out
if __name__ == "__main__":
    test = "test" in sys.argv; jobs = [(i, s) for i, sp in enumerate(A.SPECS) if sp[1] is not None for s in SEEDS]
    if test: jobs = jobs[::23][:3]
    rows = []
    with mp.Pool(os.cpu_count() or 2) as pool:
        for rr in pool.imap_unordered(work, jobs, chunksize=1): rows += rr
    out = "length_test.csv" if test else "length_results.csv"
    with open(out, "w", newline="") as f: w = csv.writer(f); w.writerow(H); w.writerows(rows)
    print("DONE", out, len(jobs), "tasks")
