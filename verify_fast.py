import os, io, contextlib, time, statistics
from dataset_loader import load_dataset
from pta import PTA
from cleanup import DFACleanup
from recursive_merging import RecursiveMerger
from rpni_merging import RPNIMerger
from fast_mergers import FastRecursiveMerger, FastRPNIMerger

def canon(pta):
    return sorted((s.id, tuple(sorted((a, t.id) for a, t in s.transitions.items())), s.is_accepting) for s in pta.states.values()), pta.initial_state.id

def run(cls, pos, neg):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        t0 = time.perf_counter()
        pta = PTA(); pta.build_pta(pos); m = cls(pta); pta = m.run(neg)
        DFACleanup().remove_unreachable_states(pta)
        t = time.perf_counter() - t0
    return m, canon(pta), t

pairs = [("PSM-DFA", RecursiveMerger, FastRecursiveMerger), ("RPNI", RPNIMerger, FastRPNIMerger)]
allsame = True; tm = {p[0]: {"std": [], "hard": []} for p in pairs}
for folder in ("benchmark_datasets", "hard_datasets"):
    for fn in sorted(os.listdir(folder)):
        pos, neg = load_dataset(os.path.join(folder, fn))
        for name, A, B in pairs:
            ta, tb = [], []
            for r in range(3):
                ma, ca, t1 = run(A, pos, neg); mb, cb, t2 = run(B, pos, neg); ta.append(t1); tb.append(t2)
            same = (ma.merged_pairs == mb.merged_pairs and ma.accepted_merges == mb.accepted_merges
                    and ma.rejected_merges == mb.rejected_merges and ca == cb
                    and getattr(ma, "accepted_scores", None) == getattr(mb, "accepted_scores", None))
            allsame &= same
            tm[name]["std" if folder.startswith("b") else "hard"].append(statistics.median(ta) / statistics.median(tb))
            if not same: print("DIFFERENT:", name, fn)
print("ALL 40 RUNS IDENTICAL (merge order, scores, counts, final automaton):", allsame)
for n in tm:
    print(n, "speed-up original/fast, median  standard: %.1fx  hard: %.1fx" % (statistics.median(tm[n]["std"]), statistics.median(tm[n]["hard"])),
          " max: %.1fx" % max(tm[n]["std"] + tm[n]["hard"]))
