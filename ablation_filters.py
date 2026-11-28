# ablation_filters.py
# Ablation of PSM-DFA's candidate-pair filters, plus RPNI with the same filters.
# Same folder as pta.py, recursive_merging.py, recursive_scoring.py, rpni_merging.py,
# cleanup.py, accuracy.py, dataset_loader.py.   Run: python ablation_filters.py
import os, io, csv, time, contextlib
from dataset_loader import load_dataset
from pta import PTA
from cleanup import DFACleanup
from recursive_merging import RecursiveMerger
from recursive_scoring import RecursiveScorer
from rpni_merging import RPNIMerger
from accuracy import AccuracyEvaluator

FOLDERS = ["benchmark_datasets", "hard_datasets"]


def eligible(s1, s2, use_count, use_symbol):
    if s1.is_accepting != s2.is_accepting:        # always required
        return False
    if use_count and abs(len(s1.transitions) - len(s2.transitions)) > 1:
        return False
    if use_symbol and not (set(s1.transitions) & set(s2.transitions)):
        return False
    return True


class PSMVariant(RecursiveMerger):
    """PSM-DFA with switchable filters. Same scoring, folding, check and rollback."""
    def __init__(self, pta, use_count=True, use_symbol=True):
        super().__init__(pta)
        self.use_count, self.use_symbol = use_count, use_symbol

    def run(self, negative_samples):
        from copy import deepcopy
        scorer = RecursiveScorer()
        while True:
            best_score, best_pair = -1, None
            states = list(self.pta.states.values())
            for i in range(len(states)):
                for j in range(i + 1, len(states)):
                    s1, s2 = states[i], states[j]
                    if s1.id not in self.pta.states or s2.id not in self.pta.states:
                        continue
                    if (s1.id, s2.id) in self.rejected_pairs:
                        continue
                    if not eligible(s1, s2, self.use_count, self.use_symbol):
                        continue
                    sc = scorer.compute_score(s1, s2)
                    if sc > best_score:
                        best_score, best_pair = sc, (s1, s2)
            if best_pair is None or best_score <= 0:
                break
            s1, s2 = best_pair
            self.total_attempts += 1
            backup = deepcopy(self.pta)
            self.merge_states(s1, s2)
            if self.is_consistent(negative_samples):
                self.accepted_merges += 1
                self.accepted_scores.append(best_score)
                self.merged_pairs.append(f"{s2.id} -> {s1.id}")
            else:
                self.rejected_merges += 1
                self.pta.__dict__ = backup.__dict__
                self.rejected_pairs.add((s1.id, s2.id))
        return self.pta


class RPNIFiltered(RPNIMerger):
    """RPNI that only attempts red/blue pairs passing the PSM-DFA filters."""
    def try_merge(self, red_id, blue_id, negative_samples):
        r, b = self.pta.states.get(red_id), self.pta.states.get(blue_id)
        if r is None or b is None or not eligible(r, b, True, True):
            return False
        return super().try_merge(red_id, blue_id, negative_samples)


VARIANTS = {
    "PSM full filters":      lambda p: PSMVariant(p, True, True),
    "PSM count-only":        lambda p: PSMVariant(p, True, False),
    "PSM symbol-only":       lambda p: PSMVariant(p, False, True),
    "PSM no filters":        lambda p: PSMVariant(p, False, False),
    "RPNI (plain)":          lambda p: RPNIMerger(p),
    "RPNI + PSM filters":    lambda p: RPNIFiltered(p),
}


def run(make, pos, neg):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        t0 = time.perf_counter()
        pta = PTA(); pta.build_pta(pos); orig = len(pta.states)
        m = make(pta); pta = m.run(neg)
        DFACleanup().remove_unreachable_states(pta)
        sec = time.perf_counter() - t0
        acc = AccuracyEvaluator(pta).evaluate(pos, neg)["accuracy"]
    return orig, len(pta.states), m.accepted_merges, m.rejected_merges, round(sec, 4), acc


def main():
    rows = []
    for folder in FOLDERS:
        if not os.path.isdir(folder):
            print("[skip]", folder); continue
        for fn in sorted(os.listdir(folder)):
            if not fn.endswith(".txt"): continue
            pos, neg = load_dataset(os.path.join(folder, fn))
            for name, make in VARIANTS.items():
                o, red, a, r, sec, acc = run(make, pos, neg)
                rows.append([fn, name, o, red, a, r, sec, acc])
            print(fn, {n: next(x[3] for x in rows if x[0] == fn and x[1] == n) for n in VARIANTS})
    with open("ablation_filters.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Dataset", "Variant", "PTA States", "Final States", "Accepted", "Rejected", "Seconds", "Accuracy"])
        w.writerows(rows)
    print("Wrote ablation_filters.csv")


if __name__ == "__main__":
    main()
