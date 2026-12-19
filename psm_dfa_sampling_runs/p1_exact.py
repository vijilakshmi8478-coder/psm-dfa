# p1_exact.py - exact merged-study sampler (tasks.gen_tasks, 30 pos + 30 neg), 20 fresh seeds per benchmark, noise 0/10, rpni / edsm_h / psm_h (hold-out rho)
import csv, os, random, time, zlib, multiprocessing as mp
import tasks, fastlearn as F, fasttol as FT, ens_pilot as E
T0 = None
def init():
    global T0
    old = {(t["name"], t["seed"]) for t in tasks.gen_tasks(60)}
    T0 = [t for t in tasks.gen_tasks(80) if (t["name"], t["seed"]) not in old]
def work(i):
    t = T0[i]; out = []
    for p in (0, 10):
        r2 = random.Random(f"{t['name']}|{t['seed']}|{p}|x"); pos = []; neg = []
        for s in t["pos"]: (neg if r2.random() < p / 100 else pos).append(s)
        for s in t["neg"]: (pos if r2.random() < p / 100 else neg).append(s)
        if not pos or not neg: continue
        for name in ("rpni", "edsm_h", "psm_h"):
            F.DEADLINE[0] = time.time() + 60
            try:
                hs = zlib.crc32(f"{t['name']}|{t['seed']}|{p}|{name}".encode())
                if name == "rpni": T, l = F.rpni(pos, neg)
                elif name == "edsm_h": rho = E.holdout(lambda a, b, r: FT.edsm_tol(a, b, r), pos, neg, hs); T, l = FT.edsm_tol(pos, neg, rho)
                else: rho = E.holdout(lambda a, b, r: F.psm_bf(a, b, r), pos, neg, hs); T, l = F.psm_bf(pos, neg, rho)
                out.append([t["name"], t["seed"], p, name, round(tasks.bacc(lambda s: F.accepts(T, l, s), t["test"]), 2)])
            except TimeoutError: pass
            finally: F.DEADLINE[0] = None
    return out
if __name__ == "__main__":
    init(); print(len(T0), "tasks", flush=True); rows = []
    with mp.Pool(os.cpu_count() or 2, initializer=init) as pool:
        for rr in pool.imap_unordered(work, range(len(T0)), chunksize=1): rows += rr
    with open("p1_exact_results.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(["Benchmark", "Seed", "NoisePct", "Learner", "BalancedAcc"]); w.writerows(rows)
    print("DONE")
