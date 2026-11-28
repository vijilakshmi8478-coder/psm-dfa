# run_sens.py - 30 samples per benchmark: baselines, hybrids and the PSM sensitivity study -> sens_results.csv
import csv, sys, multiprocessing as mp
import tasks, exp_core as X

NSEEDS = 30
D = dict(w=(0.35,0.25,0.15,0.10,0.15), gamma=0.85, dmax=4, lam=0.70)
def cfg(**kw): d = dict(D); d.update(kw); return d
CONFIGS = [("baseline", "RPNI", ("rpni",)), ("baseline", "EDSM", ("hyb", "edsm")),
           ("hybrid", "EDSM+PSM tie-break (H1)", ("hyb", "h1")), ("hybrid", "PSM+EDSM tie-break (H2)", ("hyb", "h2")),
           ("hybrid", "PSM on augmented PTA", ("hyb", "psm")),
           ("sens", "PSM blue-fringe (default)", ("bf", cfg()))]
for g in (0.0, 0.5, 1.0, 2.0): CONFIGS.append(("sens", f"gamma={g}", ("bf", cfg(gamma=g))))
for d in (0, 1, 2, 6): CONFIGS.append(("sens", f"d_max={d}", ("bf", cfg(dmax=d))))
for l in (0.0, 0.3, 1.0): CONFIGS.append(("sens", f"lambda={l}", ("bf", cfg(lam=l))))
CONFIGS += [("sens", "weights equal", ("bf", cfg(w=(.2,.2,.2,.2,.2)))), ("sens", "weights TS only", ("bf", cfg(w=(0,1,0,0,0)))),
            ("sens", "weights TC only", ("bf", cfg(w=(0,0,1,0,0)))), ("sens", "weights no TM", ("bf", cfg(w=(.35,.25,.15,0,.15)))),
            ("control", "constant score (no ranking)", ("bf", cfg(mode="const"))), ("control", "random score", ("bf", cfg(mode="random", seed=7)))]

T = None
def init():
    global T; T = tasks.gen_tasks(NSEEDS)
def work(i):
    t = T[i]; out = []
    for grp, name, spec in CONFIGS:
        if spec[0] == "rpni": n, b = X.run_rpni(t)
        elif spec[0] == "hyb": n, b = X.run_hyb(t, spec[1])
        else: n, b = X.run_psm_bf(t, **spec[1])
        out.append([grp, name, t["name"], t["seed"], n, round(b, 3)])
    return out

if __name__ == "__main__":
    init(); N = len(T); print("tasks", N, "configs", len(CONFIGS), flush=True)
    rows = []
    with mp.Pool(2, initializer=init) as p:
        for k, r in enumerate(p.imap(work, range(N), chunksize=2)):
            rows += r
            if k % 30 == 0: print("done", k, flush=True)
    with open("sens_results.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["Group", "Config", "Benchmark", "Seed", "Final States", "Held-out Balanced Acc (%)"]); w.writerows(rows)
    print("written", len(rows))
