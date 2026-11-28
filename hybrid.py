# hybrid.py  -  EDSM blue-fringe whose merge-ranking key can include the PSM score.
#   mode "edsm": key = evidence                      (plain EDSM, as edsm_bluefringe.py)
#   mode "h1"  : key = (evidence, PSM)               (PSM breaks EDSM ties)
#   mode "h2"  : key = (PSM, evidence)               (EDSM evidence breaks PSM ties)
#   mode "psm" : key = PSM only (tie -> first pair)  (PSM on the augmented PTA)
from edsm_bluefringe import build_apta, try_merge, prune, accepts   # reuse verified pieces

DEFAULT = dict(w=(0.35, 0.25, 0.15, 0.10, 0.15), gamma=0.85, dmax=4, lam=0.70)

def _local(auto, a, b, w):
    A, B = auto[a], auto[b]
    acc = 1.0 if (A["l"] == 1) == (B["l"] == 1) else 0.0
    s1, s2 = set(A["t"]), set(B["t"])
    u = s1 | s2
    ts = 1.0 if not u else len(s1 & s2) / len(u)
    c1, c2 = len(A["t"]), len(B["t"]); m = max(c1, c2)
    tc = 1.0 if m == 0 else 1 - abs(c1 - c2) / m
    e1, e2 = c1 == 0, c2 == 0
    tm = 1.0 if (e1 and e2) else (0.0 if e1 != e2 else 0.5)
    ss = (ts + tc) / 2
    return w[0] * acc + w[1] * ts + w[2] * tc + w[3] * tm + w[4] * ss

def _rec(auto, a, b, depth, visited, cfg):
    pair = (a, b)
    if pair in visited:
        return 0.5
    visited = visited | {pair}
    cur = _local(auto, a, b, cfg["w"])
    if depth >= cfg["dmax"]:
        return round(cur, 4)
    common = set(auto[a]["t"]) & set(auto[b]["t"])
    tot = 0.0
    for s in common:
        tot += _rec(auto, auto[a]["t"][s], auto[b]["t"][s], depth + 1, visited, cfg)
    fut = tot / len(common) if common else 0
    return round((cur + cfg["gamma"] * fut) / (1 + cfg["gamma"]), 4)

def psm_score(auto, a, b, cfg=DEFAULT):
    rs = _rec(auto, a, b, 0, frozenset(), cfg)
    return round(cfg["lam"] * rs + round(1 - cfg["lam"], 10) * _local(auto, a, b, cfg["w"]), 4)

def learn(pos, neg, mode="h1", cfg=DEFAULT, K=10.0):
    auto = build_apta(pos, neg)
    red = [0]
    while True:
        redset = set(red)
        blue = sorted({t for r in red for t in auto[r]["t"].values() if t not in redset})
        if not blue:
            break
        options, promote = [], None
        for b in blue:
            cands = []
            for r in red:
                res = try_merge(auto, r, b)
                if res is not None:
                    cands.append((res[1], r, b, res))
            if not cands:
                promote = b
                break
            options += cands
        if promote is not None:
            red.append(promote)
            continue
        def key(o):
            ev, r, b, _ = o
            if mode == "edsm": return (ev, -r, -b)
            p = psm_score(auto, r, b, cfg)
            if mode == "h1": return (ev, p, -r, -b)
            if mode == "h2": return (p, ev, -r, -b)
            if mode == "h3": return (ev + K * p, -r, -b)       # additive: evidence + K*PSM
            return (p, -r, -b)
        _, r, b, (A, _s, find) = max(options, key=key)
        auto = A
        red = sorted({find(x) for x in red})
    return prune(auto)
