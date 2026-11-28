# benchmark_timing_variants.py
# Fair timing of RPNI, PSM red/blue, PSM blue-fringe and PSM-DFA (global) on the 20 datasets.
# Same method as benchmark_timing.py: per dataset all methods run back to back, REPEATS times,
# with the order rotated each repeat; printing suppressed; first pass is a discarded warm-up;
# only PTA build + merging + unreachable-state cleanup is timed.
# Put this file next to pta.py, recursive_merging.py, rpni_merging.py, psm_variants.py,
# cleanup.py, dataset_loader.py and the dataset folders.  Run it with F5 in IDLE.
# Close other programs and plug in the charger first.  Output: timing_variants_raw.csv,
# timing_variants_summary.csv

import os, io, csv, gc, time, statistics, contextlib
from dataset_loader import load_dataset
from pta import PTA
from cleanup import DFACleanup
from recursive_merging import RecursiveMerger
from rpni_merging import RPNIMerger
from psm_variants import PSMRedBlue, PSMBlueFringe

FOLDERS = ["benchmark_datasets", "hard_datasets"]   # <- edit to your folder names
REPEATS = 7
RAW_CSV = "timing_variants_raw.csv"
SUMMARY_CSV = "timing_variants_summary.csv"
METHODS = {"RPNI": RPNIMerger, "PSM red/blue": PSMRedBlue,
           "PSM blue-fringe": PSMBlueFringe, "PSM-DFA": RecursiveMerger}


def run_once(name, positive, negative):
    gc.collect()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        t0 = time.perf_counter()
        pta = PTA(); pta.build_pta(positive)
        merger = METHODS[name](pta)
        pta = merger.run(negative)
        DFACleanup().remove_unreachable_states(pta)
        t1 = time.perf_counter()
    return t1 - t0, len(pta.states), merger.accepted_merges, merger.rejected_merges


def quartiles(xs):
    xs = sorted(xs)
    if len(xs) < 4:
        return xs[0], xs[-1]
    q = statistics.quantiles(xs, n=4)
    return q[0], q[2]


def main():
    datasets = []
    for folder in FOLDERS:
        if not os.path.isdir(folder):
            print(f"[skip] folder not found: {folder}"); continue
        for fn in sorted(os.listdir(folder)):
            if fn.endswith(".txt"):
                datasets.append((folder, fn))
    if not datasets:
        raise SystemExit("No datasets found. Edit FOLDERS at the top of the script.")

    names = list(METHODS)
    raw_rows, summary_rows = [], []
    for folder, fn in datasets:
        pos, neg = load_dataset(os.path.join(folder, fn))
        times = {m: [] for m in names}
        results = {m: set() for m in names}
        for m in names:                                  # warm-up, discarded
            run_once(m, pos, neg)
        for r in range(REPEATS):
            k = r % len(names)
            for m in names[k:] + names[:k]:              # rotate the order each repeat
                sec, st, acc, rej = run_once(m, pos, neg)
                times[m].append(sec); results[m].add((st, acc, rej))
                raw_rows.append([fn, m, r + 1, round(sec, 5), st, acc, rej])
        for m in names:
            ts = times[m]; q1, q3 = quartiles(ts)
            st, acc, rej = sorted(results[m])[0]
            summary_rows.append([fn, m, st, acc, rej, round(statistics.mean(ts), 4),
                                 round(statistics.stdev(ts), 4), round(statistics.median(ts), 4),
                                 round(q1, 4), round(q3, 4),
                                 "yes" if len(results[m]) == 1 else "NO",
                                 round(statistics.median(ts) / statistics.median(times["RPNI"]), 2)])
        print(f"{fn:16s} " + "  ".join(f"{m} {statistics.median(times[m]):.4f}s" for m in names), flush=True)

    with open(RAW_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Dataset", "Method", "Run", "Seconds", "Final States", "Accepted", "Rejected"])
        w.writerows(raw_rows)
    with open(SUMMARY_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Dataset", "Method", "States", "Acc", "Rej", "Mean(s)", "SD(s)", "Median(s)",
                    "Q1(s)", "Q3(s)", "Deterministic", "Median ratio to RPNI"])
        w.writerows(summary_rows)
    print(f"\nWrote {RAW_CSV} and {SUMMARY_CSV}")


if __name__ == "__main__":
    main()
