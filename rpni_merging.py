from copy import deepcopy


class RPNIMerger:

    def __init__(self, pta):

        self.pta = pta

        self.merged_pairs = []

        self.red_ids = []
        self.blue_ids = []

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
    # ID-BASED CHILD LOOKUP
    # -----------------------------------
    def children_ids(self, state):

        return [child.id for child in state.transitions.values()]

    # -----------------------------------
    # INITIALIZE RED / BLUE (BY ID)
    # -----------------------------------
    def initialize_sets(self):

        self.red_ids = [self.pta.initial_state.id]

        self.update_blue()

    # -----------------------------------
    # REBUILD BLUE FRONTIER FROM LIVE PTA
    # -----------------------------------
    def update_blue(self):

        blue = []

        for rid in self.red_ids:

            red_state = self.pta.states.get(rid)

            if red_state is None:
                continue

            for cid in self.children_ids(red_state):

                if (
                    cid not in self.red_ids
                    and cid not in blue
                    and cid in self.pta.states
                ):
                    blue.append(cid)

        self.blue_ids = blue

    # -----------------------------------
    # RESOLVE A STATE TO ITS SURVIVOR
    # -----------------------------------
    def _resolve(self, state, redirect_map):

        while state.id in redirect_map:
            state = redirect_map[state.id]

        return state

    # -----------------------------------
    # RECURSIVE CONFLICT-DRIVEN FOLD MERGE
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

            for state in self.pta.states.values():
                for symbol, target in list(state.transitions.items()):
                    if target.id == q2.id:
                        state.transitions[symbol] = q1

            for symbol, target2 in list(q2.transitions.items()):

                if symbol not in q1.transitions:
                    q1.transitions[symbol] = target2
                else:
                    target1 = q1.transitions[symbol]
                    if target1.id != target2.id:
                        worklist.append((target1, target2))

            if q2.is_accepting:
                q1.is_accepting = True

            redirect_map[q2.id] = q1

            if q2.id in self.pta.states:
                del self.pta.states[q2.id]

        for state in self.pta.states.values():
            for symbol, target in list(state.transitions.items()):
                resolved = self._resolve(target, redirect_map)
                if resolved.id != target.id:
                    state.transitions[symbol] = resolved

        self.pta.initial_state = self._resolve(
            self.pta.initial_state, redirect_map
        )

    # -----------------------------------
    # ATTEMPT ONE MERGE (BY ID)
    # -----------------------------------
    def try_merge(self, red_id, blue_id, negative_samples):

        red_state = self.pta.states.get(red_id)
        blue_state = self.pta.states.get(blue_id)

        if red_state is None or blue_state is None:
            return False

        if red_state.is_accepting != blue_state.is_accepting:
            return False

        backup = deepcopy(self.pta)

        self.total_attempts += 1

        print(f"\nAttempting Merge {blue_id} into {red_id}")

        self.merge_states(red_state, blue_state)

        if self.is_consistent(negative_samples):

            print("Merge Accepted")

            self.accepted_merges += 1

            self.merged_pairs.append(f"{blue_id} -> {red_id}")

            return True

        else:

            print("Merge Rejected (Negative Sample Conflict)")

            self.pta.__dict__ = backup.__dict__

            self.rejected_merges += 1

            return False

    # -----------------------------------
    # CLASSICAL RPNI (RED/BLUE, BFS ORDER)
    # -----------------------------------
    def run(self, negative_samples):

        self.initialize_sets()

        while len(self.blue_ids) > 0:

            blue_id = self.blue_ids.pop(0)

            if blue_id not in self.pta.states:
                continue

            merged = False

            for red_id in list(self.red_ids):

                if red_id not in self.pta.states:
                    continue

                if self.try_merge(red_id, blue_id, negative_samples):
                    merged = True
                    self.update_blue()
                    break

            if not merged:

                if blue_id in self.pta.states:
                    self.red_ids.append(blue_id)

                self.update_blue()

        return self.pta
