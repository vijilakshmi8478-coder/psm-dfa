import csv, multiprocessing as mp, statistics as st
import tasks, edsm_bluefringe as E
def learn_thr(pos, neg, thr):
    auto = E.build_apta(pos, neg); red = [0]
    while True:
        rs = set(red); blue = sorted({t for r in red for t in auto[r]["t"].values() if t not in rs})
        if not blue: break
        options, promote = [], None
        for b in blue:
            c = []
            for r in red:
                res = E.try_merge(auto, r, b)
                if res is not None and res[1] >= thr: c.append((res[1], r, b, res))
            if not c: promote = b; break
            options += c
        if promote is not None: red.append(promote); continue
        _, r, b, (A, _s, find) = max(options, key=lambda o: (o[0], -o[1], -o[2]))
        auto = A; red = sorted({find(x) for x in red})
    return E.prune(auto)
T = None
def init():
    global T; T = tasks.gen_tasks(10)
def work(i):
    t = T[i]; out = []
    for thr in (1, 2, 3):
        a = learn_thr(t["pos"], t["neg"], thr)
        out.append((thr, t["name"], t["seed"], len(a), tasks.bacc(lambda s: E.accepts(a, s), t["test"])))
    return out
if __name__ == "__main__":
    init()
    with mp.Pool(2, initializer=init) as p: rows = [r for rr in p.imap(work, range(len(T)), chunksize=2) for r in rr]
    with open("edsm_thr_results.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["Threshold", "Benchmark", "Seed", "States", "Bacc"]); w.writerows(rows)
    bench = list(dict.fromkeys(r[1] for r in rows))
    print("thr  all  " + " ".join(b[-4:].rjust(5) for b in bench))
    for thr in (1, 2, 3):
        rs = [r for r in rows if r[0] == thr]
        print(thr, f"{st.mean(r[4] for r in rs):5.1f}", " ".join(f"{st.mean(r[4] for r in rs if r[1]==b):5.1f}" for b in bench))
