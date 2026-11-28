# benchmark_timing.py
# Fair timing comparison of PSM-DFA (RecursiveMerger) and RPNI (RPNIMerger).
# Put this file in the same folder as pta.py, recursive_merging.py, rpni_merging.py,
# cleanup.py, dataset_loader.py and run:  python benchmark_timing.py
#
# Method: per dataset, both algorithms are run back to back, REPEATS times, alternating
# which one goes first. Printing is suppressed and only the algorithm is timed
# (PTA build + merging + unreachable-state cleanup). The first pass is a discarded warm-up.

import os, io, csv, gc, time, statistics, contextlib

from dataset_loader import load_dataset
from pta import PTA
from cleanup import DFACleanup
from recursive_merging import RecursiveMerger
from rpni_merging import RPNIMerger

FOLDERS = ["benchmark_datasets", "hard_datasets"]   # <- edit to your folder names
REPEATS = 7
RAW_CSV = "timing_raw.csv"
SUMMARY_CSV = "timing_summary.csv"


def run_once(method, positive, negative):
    """Returns (seconds, final_states, accepted, rejected). Output is suppressed."""
    gc.collect()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        t0 = time.perf_counter()
        pta = PTA()
        pta.build_pta(positive)
        merger = RecursiveMerger(pta) if method == "PSM-DFA" else RPNIMerger(pta)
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
            print(f"[skip] folder not found: {folder}")
            continue
        for fn in sorted(os.listdir(folder)):
            if fn.endswith(".txt"):
                datasets.append((folder, fn))
    if not datasets:
        raise SystemExit("No datasets found. Edit FOLDERS at the top of the script.")

    raw_rows, summary_rows = [], []
    for folder, fn in datasets:
        pos, neg = load_dataset(os.path.join(folder, fn))
        times = {"PSM-DFA": [], "RPNI": []}
        results = {"PSM-DFA": set(), "RPNI": set()}

        # warm-up (discarded)
        for m in ("PSM-DFA", "RPNI"):
            run_once(m, pos, neg)

        for r in range(REPEATS):
            order = ["PSM-DFA", "RPNI"] if r % 2 == 0 else ["RPNI", "PSM-DFA"]
            for m in order:
                sec, st, acc, rej = run_once(m, pos, neg)
                times[m].append(sec)
                results[m].add((st, acc, rej))
                raw_rows.append([fn, m, r + 1, round(sec, 5), st, acc, rej])

        row = [fn]
        for m in ("PSM-DFA", "RPNI"):
            ts = times[m]
            q1, q3 = quartiles(ts)
            sd = statistics.stdev(ts) if len(ts) > 1 else 0.0
            deterministic = len(results[m]) == 1
            st, acc, rej = sorted(results[m])[0]
            row += [st, acc, rej, round(statistics.mean(ts), 4), round(sd, 4),
                    round(statistics.median(ts), 4), round(q1, 4), round(q3, 4),
                    "yes" if deterministic else "NO"]
        ratio = statistics.median(times["PSM-DFA"]) / statistics.median(times["RPNI"])
        row.append(round(ratio, 2))
        summary_rows.append(row)
        print(f"{fn:18s} PSM {statistics.median(times['PSM-DFA']):8.4f}s  "
              f"RPNI {statistics.median(times['RPNI']):8.4f}s  ratio {ratio:5.2f}")

    with open(RAW_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Dataset", "Method", "Run", "Seconds", "Final States", "Accepted", "Rejected"])
        w.writerows(raw_rows)

    hdr = ["Dataset"]
    for m in ("PSM", "RPNI"):
        hdr += [f"{m} States", f"{m} Acc", f"{m} Rej", f"{m} Mean(s)", f"{m} SD(s)",
                f"{m} Median(s)", f"{m} Q1(s)", f"{m} Q3(s)", f"{m} Deterministic"]
    hdr += ["Median ratio PSM/RPNI"]
    with open(SUMMARY_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows(summary_rows)
    print(f"\nWrote {RAW_CSV} and {SUMMARY_CSV}")


if __name__ == "__main__":
    main()
