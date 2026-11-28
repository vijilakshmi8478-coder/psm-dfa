# fast_mergers.py
# Faster versions of RecursiveMerger (PSM-DFA) and RPNIMerger that make EXACTLY the same merge
# decisions as the originals. Two changes only:
#   1. A light snapshot/restore replaces deepcopy of the whole automaton before each tentative merge.
#   2. (PSM-DFA) predictive scores are cached; after an accepted merge only the scores of states
#      within d_max steps of a changed state are recomputed.
# Console printing of "Attempting merge..." is omitted.
from recursive_merging import RecursiveMerger
from rpni_merging import RPNIMerger
from recursive_scoring import RecursiveScorer


def snapshot(pta):
    return (dict(pta.states), pta.initial_state,
            {sid: (dict(s.transitions), s.is_accepting) for sid, s in pta.states.items()})


def restore(pta, snap):
    states, init, data = snap
    pta.states = states
    pta.initial_state = init
    for sid, (tr, acc) in data.items():
        s = states[sid]
        s.transitions = tr
        s.is_accepting = acc


def signature(state):
    return (tuple(sorted((sym, t.id) for sym, t in state.transitions.items())), state.is_accepting)


class FastRecursiveMerger(RecursiveMerger):

    def run(self, negative_samples):
        scorer = RecursiveScorer()
        cache = {}
        while True:
            best_score, best_pair = -1, None
            states = list(self.pta.states.values())
            for i in range(len(states)):
                for j in range(i + 1, len(states)):
                    s1, s2 = states[i], states[j]
                    if s1.id not in self.pta.states or s2.id not in self.pta.states:
                        continue
                    key = (s1.id, s2.id)
                    if key in self.rejected_pairs:
                        continue
                    if s1.is_accepting != s2.is_accepting:
                        continue
                    if abs(len(s1.transitions) - len(s2.transitions)) > 1:
                        continue
                    if not (set(s1.transitions) & set(s2.transitions)):
                        continue
                    score = cache.get(key)
                    if score is None:
                        score = scorer.compute_score(s1, s2)
                        cache[key] = score
                    if score > best_score:
                        best_score, best_pair = score, (s1, s2)
            if best_pair is None or best_score <= 0:
                break
            s1, s2 = best_pair
            self.total_attempts += 1
            snap = snapshot(self.pta)
            before = {sid: signature(s) for sid, s in self.pta.states.items()}
            self.merge_states(s1, s2)
            if self.is_consistent(negative_samples):
                self.accepted_merges += 1
                self.accepted_scores.append(best_score)
                self.merged_pairs.append(f"{s2.id} -> {s1.id}")
                self._invalidate(cache, before, scorer.max_depth)
            else:
                self.rejected_merges += 1
                restore(self.pta, snap)
                self.rejected_pairs.add((s1.id, s2.id))
        return self.pta

    def _invalidate(self, cache, before, depth):
        states = self.pta.states
        changed = {sid for sid, s in states.items() if before.get(sid) != signature(s)}
        deleted = set(before) - set(states)
        preds = {}
        for sid, s in states.items():
            for t in s.transitions.values():
                preds.setdefault(t.id, set()).add(sid)
        affected, frontier = set(changed), set(changed)
        for _ in range(depth):
            frontier = {p for x in frontier for p in preds.get(x, ())} - affected
            affected |= frontier
        affected |= deleted
        for key in [k for k in cache if k[0] in affected or k[1] in affected]:
            del cache[key]


class FastRPNIMerger(RPNIMerger):

    def try_merge(self, red_id, blue_id, negative_samples):
        red_state = self.pta.states.get(red_id)
        blue_state = self.pta.states.get(blue_id)
        if red_state is None or blue_state is None:
            return False
        if red_state.is_accepting != blue_state.is_accepting:
            return False
        snap = snapshot(self.pta)
        self.total_attempts += 1
        self.merge_states(red_state, blue_state)
        if self.is_consistent(negative_samples):
            self.accepted_merges += 1
            self.merged_pairs.append(f"{blue_id} -> {red_id}")
            return True
        restore(self.pta, snap)
        self.rejected_merges += 1
        return False
