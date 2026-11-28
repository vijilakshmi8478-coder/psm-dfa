DEBUG = False

from copy import deepcopy
from recursive_scoring import RecursiveScorer


class RecursiveMerger:

    def __init__(self, pta):

        self.pta = pta

        self.merged_pairs = []

        self.rejected_pairs = set()
        self.accepted_scores = []

        # Statistics
        self.accepted_merges = 0
        self.rejected_merges = 0
        self.total_attempts = 0

    # -----------------------------------
    # CHECK STRING ACCEPTANCE
    # -----------------------------------
    def accepts(self, string):

        current = self.pta.initial_state

        for symbol in string:

            if symbol not in current.transitions:
                return False

            current = current.transitions[symbol]

        return current.is_accepting

    # -----------------------------------
    # NEGATIVE SAMPLE CONSISTENCY
    # -----------------------------------
    def is_consistent(self, negative_samples):

        for string in negative_samples:

            if self.accepts(string):
                return False

        return True

    # -----------------------------------
    # RESOLVE A STATE TO ITS SURVIVING
    # REPRESENTATIVE AFTER FOLDING
    # -----------------------------------
    def _resolve(self, state, redirect_map):

        while state.id in redirect_map:
            state = redirect_map[state.id]

        return state

    # -----------------------------------
    # MERGE STATES (RECURSIVE CONFLICT-DRIVEN FOLD)
    # -----------------------------------
    def merge_states(self, state1, state2):

        redirect_map = {}
        worklist = [(state1, state2)]

        while worklist:

            q1, q2 = worklist.pop()

            q1 = self._resolve(q1, redirect_map)
            q2 = self._resolve(q2, redirect_map)

            if q1.id == q2.id:
                continue

            # Redirect incoming transitions
            for state in self.pta.states.values():
                for symbol, target in list(state.transitions.items()):
                    if target.id == q2.id:
                        state.transitions[symbol] = q1

            # Fold outgoing transitions; queue conflicting
            # targets for recursive merging instead of
            # heuristically picking a winner
            for symbol, target2 in list(q2.transitions.items()):

                if symbol not in q1.transitions:
                    q1.transitions[symbol] = target2
                else:
                    target1 = q1.transitions[symbol]
                    if target1.id != target2.id:
                        worklist.append((target1, target2))

            # Accepting propagation
            if q2.is_accepting:
                q1.is_accepting = True

            redirect_map[q2.id] = q1

            # Remove merged state
            if q2.id in self.pta.states:
                del self.pta.states[q2.id]

        # Final safety pass: re-point any leftover transitions
        # to their surviving representative state
        for state in self.pta.states.values():
            for symbol, target in list(state.transitions.items()):
                resolved = self._resolve(target, redirect_map)
                if resolved.id != target.id:
                    state.transitions[symbol] = resolved

        # Resolve initial state in case it was folded away
        self.pta.initial_state = self._resolve(
            self.pta.initial_state, redirect_map
        )

    # -----------------------------------
    # RUN MERGING
    # -----------------------------------
    def run(self, negative_samples):

        scorer = RecursiveScorer()

        while True:

            best_score = -1
            best_pair = None

            states = list(self.pta.states.values())

            # Find best pair
            for i in range(len(states)):

                for j in range(i + 1, len(states)):

                    s1 = states[i]
                    s2 = states[j]

                    # Skip states that no longer exist because
                    # they were folded away during a previous
                    # merge in this same scan
                    if s1.id not in self.pta.states:
                        continue

                    if s2.id not in self.pta.states:
                        continue

                    pair_key = (s1.id, s2.id)

                    if pair_key in self.rejected_pairs:
                        continue

                    if s1.is_accepting != s2.is_accepting:
                        continue

                    if abs(len(s1.transitions) - len(s2.transitions)) > 1:
                        continue

                    common = set(s1.transitions.keys()).intersection(
                        set(s2.transitions.keys())
                    )

                    if len(common) == 0:
                        continue

                    score = scorer.compute_score(s1, s2)

                    if DEBUG:
                        print(f"RecursiveScore({s1.id},{s2.id}) = {round(score,4)}")

                    if score > best_score:
                        best_score = score
                        best_pair = (s1, s2)

            if best_pair is None:
                break

            if best_score <= 0:
                break

            s1, s2 = best_pair

            self.total_attempts += 1

            print(f"\nAttempting Merge {s2.id} into {s1.id}")
            print(f"Merge Score : {round(best_score,4)}")

            backup = deepcopy(self.pta)

            self.merge_states(s1, s2)

            if self.is_consistent(negative_samples):

                print("Merge Accepted")

                self.accepted_merges += 1
                self.accepted_scores.append(best_score)

                self.merged_pairs.append(
                    f"{s2.id} -> {s1.id}"
                )

            else:

                print("Merge Rejected (Negative Sample Conflict)")

                self.rejected_merges += 1

                self.pta.__dict__ = backup.__dict__

                self.rejected_pairs.add(
                    (s1.id, s2.id)
                )

        return self.pta
