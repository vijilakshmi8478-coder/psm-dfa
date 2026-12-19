# protocol_study.py - Paper 2 pilot 6: does the way training samples are drawn change which learner wins?
# Python 3.10+, standard library only.   python protocol_study.py test | python protocol_study.py
# Targets: Tomita 3-7 and random DFAs with 4/8/12 states (as in the merged study). 20 fresh seeds (100-119).
# Protocols (N training strings, then labels flipped with probability = noise):
#   A  "balanced, uniform over strings": N/2 positive + N/2 negative; string length L drawn with weight 2^L (uniform over all strings, 1..hi)  [merged-study protocol]
#   B  "natural ratio, uniform length":  N strings, length uniform on 1..hi, whatever class they fall in                                     [pilots 5 protocol]
#   C  "balanced, uniform length":       N/2 + N/2, length uniform on 1..hi
#   D  "shortest first":                 the N shortest distinct strings (ties random), natural ratio
# Learners: RPNI (strict), EDSM-tol and PSM-BF-tol with rho chosen by a 70/30 hold-out.  Metric: balanced accuracy on all strings of length <= 12 not in training.
# CONFIRMATORY run of protocol_study.py on fresh seeds 300-319, with a label-free sample-coverage measure recorded for every sample (coverage_lib.py).
# FIXED RULE (see analyze_conf.py)
# OLD RULE (written before running): "protocol matters" PASSES if, comparing A with B, in at least 2 of the 6 cells (N in {60,100,200} x noise in {0,10}):
#   (i) the mean PSM-minus-EDSM gap differs between A and B by >= 3.0 points (paired Wilcoxon over tasks of d_A - d_B, Holm over the 6 cells, p<.05), AND
#   (ii) the order of the three learners by mean accuracy differs between A and B.
# C and D are reported to separate the causes (class balance versus string-length distribution) and are not part of the gate.
import csv, os, sys, time, random, zlib, multiprocessing as mp
from itertools import product
import tasks, fastlearn as F, fasttol as FT
from coverage_lib import prefix_coverage
import agree_pilot as A, ens_pilot as E
SIZES = [60, 100, 200]; NOISE = [0, 10]; SEEDS = range(300, 320); PROTOS = ["A", "B", "C", "D"]
H = ["Benchmark", "Seed", "Protocol", "N", "NoisePct", "Learner", "BalancedAcc", "TimedOut", "Coverage"]
def rand_str(rng, hi, weighted):
    L = rng.choices(range(1, hi + 1), weights=[2 ** l for l in range(1, hi + 1)])[0] if weighted else rng.randint(1, hi)
    return "".join(rng.choice("ab") for _ in range(L))
def draw(rule, hi, proto, N, rng):
    out = {}
    if proto == "D":
        for L in range(1, hi + 1):
            allL = ["".join(x) for x in product("ab", repeat=L)]; rng.shuffle(allL)
            for s in allL:
                out[s] = rule(s)
                if len(out) >= N: return list(out.items())
        return list(out.items())
    if proto == "B":
        while len(out) < N: s = rand_str(rng, hi, False); out.setdefault(s, rule(s))
        return list(out.items())
    w = proto == "A"; cnt = {True: 0, False: 0}; tries = 0
    while (cnt[True] < N // 2 or cnt[False] < N // 2) and tries < 400000:
        tries += 1; s = rand_str(rng, hi, w)
        if s in out: continue
        y = rule(s)
        if cnt[y] < N // 2: out[s] = y; cnt[y] += 1
    return list(out.items())
def work(job):
    si, seed = job; spec = A.SPECS[si]; rule = A.get_rule(spec, seed); hi = spec[2]; out = []
    test_all = [(s, rule(s)) for Lg in range(1, 13) for s in map("".join, product("ab", repeat=Lg))]
    for proto in PROTOS:
        for N in SIZES:
            rng = random.Random(zlib.crc32(f"{spec[0]}|{seed}|{proto}|{N}".encode())); smp = draw(rule, hi, proto, N, rng)
            tr = {s for s, _ in smp}; cov = round(prefix_coverage(tr, f"{spec[0]}|{seed}|{proto}|{N}"), 4); tst = [(s, y) for s, y in test_all if s not in tr]
            for p in NOISE:
                r2 = random.Random(f"{spec[0]}|{seed}|{proto}|{N}|{p}"); pos = []; neg = []
                for s, y in smp:
                    if r2.random() < p / 100: y = not y
                    (pos if y else neg).append(s)
                if not pos or not neg: continue
                for name in ("rpni", "edsm_h", "psm_h"):
                    F.DEADLINE[0] = time.time() + 60
                    try:
                        hs = zlib.crc32(f"{spec[0]}|{seed}|{proto}|{N}|{p}|{name}".encode())
                        if name == "rpni": T, l = F.rpni(pos, neg)
                        elif name == "edsm_h": rho = E.holdout(lambda a, b, r: FT.edsm_tol(a, b, r), pos, neg, hs); T, l = FT.edsm_tol(pos, neg, rho)
                        else: rho = E.holdout(lambda a, b, r: F.psm_bf(a, b, r), pos, neg, hs); T, l = F.psm_bf(pos, neg, rho)
                        out.append([spec[0], seed, proto, N, p, name, round(tasks.bacc(lambda s: F.accepts(T, l, s), tst), 2), 0, cov])
                    except TimeoutError: out.append([spec[0], seed, proto, N, p, name, "", 1, cov])
                    finally: F.DEADLINE[0] = None
    return out
if __name__ == "__main__":
    test = "test" in sys.argv; jobs = [(i, s) for i in range(len(A.SPECS)) for s in SEEDS]
    if test: jobs = jobs[::41][:3]
    rows = []; t0 = time.time()
    with mp.Pool(os.cpu_count() or 2) as pool:
        for k, rr in enumerate(pool.imap_unordered(work, jobs, chunksize=1)):
            rows += rr
            if k % 10 == 0: print(k, "of", len(jobs), round(time.time() - t0), "s", flush=True)
    out = "conf_test.csv" if test else "conf_results.csv"
    with open(out, "w", newline="") as f: w = csv.writer(f); w.writerow(H); w.writerows(rows)
    print("DONE", out)
