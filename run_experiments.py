# run_experiments.py
# Compares RPNI, PSM-DFA, PSM red/blue, PSM blue-fringe, EDSM blue-fringe and the EDSM+PSM hybrid on all datasets.
# Output: extended_results.csv   (put next to the other project files; run: python run_experiments.py)
import os, io, csv, time, itertools, statistics, contextlib
from dataset_loader import load_dataset
from pta import PTA
from cleanup import DFACleanup
from recursive_merging import RecursiveMerger
from rpni_merging import RPNIMerger
from psm_variants import PSMRedBlue, PSMBlueFringe
import edsm_bluefringe as edsm
import hybrid

FOLDERS = ["benchmark_datasets", "hard_datasets"]
REPEATS = 3          # timing repeats (median reported)
TEST_LEN = 12        # held-out strings: all binary strings of length 1..TEST_LEN
# target rules (known for B2-B10 and Hard 1-10); add Benchmark 1 here if its rule is known
RULES = {
    "benchmark2.txt": lambda s: s.endswith("ab"),
    "benchmark3.txt": lambda s: s.endswith("ab"),
    "benchmark4.txt": lambda s: s.startswith("ab"),
    "benchmark5.txt": lambda s: "abb" in s,
    "benchmark6.txt": lambda s: len(s) % 2 == 0,
    "benchmark7.txt": lambda s: s.count("a") % 2 == 1,
    "benchmark8.txt": lambda s: "bb" not in s,
    "benchmark9.txt": lambda s: s[0] == s[-1],
    "benchmark10.txt": lambda s: s.count("a") == 2,
    # Hard set rules (from hard_benchmark_generator.py)
    "hard1.txt": lambda s: s.endswith("abab"),
    "hard2.txt": lambda s: s.startswith("aba"),
    "hard3.txt": lambda s: "abba" in s,
    "hard4.txt": lambda s: s.count("a") == 3,
    "hard5.txt": lambda s: s.count("a") % 2 == 0 and s.count("b") % 2 == 1,
    "hard6.txt": lambda s: "aba" not in s,
    "hard7.txt": lambda s: s.startswith("ab") and s.endswith("ba"),
    "hard8.txt": lambda s: s.count("abb") >= 2,
    "hard9.txt": lambda s: len(s) % 3 == 0,
    "hard10.txt": lambda s: s.endswith("ab") and s.count("a") >= 4,
}


def run_family(cls, pos, neg):
    pta = PTA(); pta.build_pta(pos)
    m = cls(pta); pta = m.run(neg)
    DFACleanup().remove_unreachable_states(pta)
    def accepts(s):
        cur = pta.initial_state
        for ch in s:
            if ch not in cur.transitions: return False
            cur = cur.transitions[ch]
        return cur.is_accepting
    return len(pta.states), m.accepted_merges, accepts


def run_edsm(pos, neg):
    auto, st = edsm.learn(pos, neg)
    return len(auto), st["accepted"], (lambda s: edsm.accepts(auto, s))


def run_hybrid(pos, neg):
    auto = hybrid.learn(pos, neg, "h1")          # EDSM evidence first, PSM score breaks ties
    return len(auto), None, (lambda s: edsm.accepts(auto, s))


METHODS = {
    "RPNI": lambda p, n: run_family(RPNIMerger, p, n),
    "PSM-DFA": lambda p, n: run_family(RecursiveMerger, p, n),
    "PSM red/blue": lambda p, n: run_family(PSMRedBlue, p, n),
    "PSM blue-fringe": lambda p, n: run_family(PSMBlueFringe, p, n),
    "EDSM blue-fringe": run_edsm,
    "EDSM+PSM hybrid": run_hybrid,
}


def timed(fn, pos, neg):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        t0 = time.perf_counter(); out = fn(pos, neg); t1 = time.perf_counter()
    return out, t1 - t0


def metrics(accepts, items):
    tp = sum(1 for s, y in items if y and accepts(s)); fn = sum(1 for s, y in items if y and not accepts(s))
    tn = sum(1 for s, y in items if not y and not accepts(s)); fp = sum(1 for s, y in items if not y and accepts(s))
    acc = (tp + tn) / len(items)
    tpr = tp / (tp + fn) if tp + fn else 0.0
    tnr = tn / (tn + fp) if tn + fp else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * tpr / (prec + tpr) if prec + tpr else 0.0
    return acc, (tpr + tnr) / 2, f1


def main():
    rows = []
    for folder in FOLDERS:
        if not os.path.isdir(folder):
            print("[skip]", folder); continue
        for fn in sorted(os.listdir(folder)):
            if not fn.endswith(".txt"): continue
            pos, neg = load_dataset(os.path.join(folder, fn))
            train = set(pos) | set(neg)
            rule = RULES.get(fn)
            test = None
            if rule:
                test = [(s, rule(s)) for L in range(1, TEST_LEN + 1)
                        for s in map("".join, itertools.product("ab", repeat=L)) if s not in train]
            times = {m: [] for m in METHODS}
            outs = {}
            for r in range(REPEATS):
                order = list(METHODS) if r % 2 == 0 else list(METHODS)[::-1]
                for m in order:
                    out, sec = timed(METHODS[m], pos, neg)
                    times[m].append(sec); outs[m] = out
            for m in METHODS:
                states, merges, accepts = outs[m]
                tr = metrics(accepts, [(s, True) for s in pos] + [(s, False) for s in neg])[0]
                if test:
                    acc, bacc, f1 = metrics(accepts, test)
                else:
                    acc = bacc = f1 = ""
                rows.append([fn, m, states, merges, round(statistics.median(times[m]), 5),
                             round(tr * 100, 2),
                             "" if acc == "" else round(acc * 100, 2),
                             "" if bacc == "" else round(bacc * 100, 2),
                             "" if f1 == "" else round(f1, 4)])
            print(fn, {m: outs[m][0] for m in METHODS})
    with open("extended_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Dataset", "Method", "Final States", "Accepted Merges", "Median Time (s)",
                    "Train Accuracy (%)", "Held-out Accuracy (%)", "Held-out Balanced Acc (%)", "Held-out F1"])
        w.writerows(rows)
    print("Wrote extended_results.csv")


if __name__ == "__main__":
    main()
