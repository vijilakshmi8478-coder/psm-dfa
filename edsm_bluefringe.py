# edsm_bluefringe.py
# Evidence-driven state merging (EDSM) with the Blue-Fringe strategy (Lang, Pearlmutter & Price, 1998).
# Own implementation: builds an augmented PTA (positives AND negatives), uses the same recursive
# fold as the PSM-DFA/RPNI code, and scores a merge by the number of merged state pairs that carry
# the same (accepting/rejecting) label. A merge that joins an accepting and a rejecting state is
# rejected. The final automaton is pruned of states that cannot reach an accepting state so that
# its size is comparable with the partial DFAs of PSM-DFA and RPNI.

def build_apta(pos, neg):
    auto = {0: {"t": {}, "l": 0}}

    def insert(s, lab):
        cur = 0
        for ch in s:
            nxt = auto[cur]["t"].get(ch)
            if nxt is None:
                nxt = len(auto)
                auto[nxt] = {"t": {}, "l": 0}
                auto[cur]["t"][ch] = nxt
            cur = nxt
        auto[cur]["l"] = lab

    for s in pos:
        insert(s, 1)
    for s in neg:
        insert(s, -1)
    return auto


def try_merge(auto, r, b):
    """Merge b into r with recursive folding on a copy. Returns (new_auto, score, find) or None."""
    A = {k: {"t": dict(v["t"]), "l": v["l"]} for k, v in auto.items()}
    parent = {}

    def find(x):
        while x in parent:
            x = parent[x]
        return x

    score = 0
    work = [(r, b)]
    while work:
        q1, q2 = work.pop()
        q1, q2 = find(q1), find(q2)
        if q1 == q2:
            continue
        l1, l2 = A[q1]["l"], A[q2]["l"]
        if l1 and l2:
            if l1 != l2:
                return None
            score += 1
        if not l1:
            A[q1]["l"] = l2
        parent[q2] = q1
        for s, t in A[q2]["t"].items():
            if s in A[q1]["t"]:
                work.append((A[q1]["t"][s], t))
            else:
                A[q1]["t"][s] = t
        del A[q2]
    for v in A.values():
        v["t"] = {s: find(t) for s, t in v["t"].items()}
    return A, score, find


def learn(pos, neg):
    """Returns (final_automaton, stats)."""
    auto = build_apta(pos, neg)
    red = [0]
    accepted = incompatible = 0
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
                if res is None:
                    incompatible += 1
                else:
                    cands.append((res[1], r, b, res))
            if not cands:
                promote = b
                break
            options += cands
        if promote is not None:
            red.append(promote)
            continue
        score, r, b, (A, _, find) = max(options, key=lambda o: (o[0], -o[1], -o[2]))
        auto = A
        accepted += 1
        red = sorted({find(x) for x in red})
    return prune(auto), {"accepted": accepted, "incompatible": incompatible}


def prune(auto):
    live = {k for k, v in auto.items() if v["l"] == 1}
    changed = True
    while changed:
        changed = False
        for k, v in auto.items():
            if k not in live and any(t in live for t in v["t"].values()):
                live.add(k)
                changed = True
    if 0 not in live:
        return {0: {"t": {}, "l": -1}}
    reach, stack = {0}, [0]
    while stack:
        x = stack.pop()
        for t in auto[x]["t"].values():
            if t in live and t not in reach:
                reach.add(t)
                stack.append(t)
    return {k: {"t": {s: t for s, t in auto[k]["t"].items() if t in reach}, "l": auto[k]["l"]} for k in reach}


def accepts(auto, string):
    cur = 0
    for ch in string:
        cur = auto[cur]["t"].get(ch)
        if cur is None:
            return False
    return auto[cur]["l"] == 1
