# recursive_scoring.py

class RecursiveScorer:

    def __init__(self, gamma=0.85, max_depth=4):

        self.gamma = gamma
        self.max_depth = max_depth

    # -----------------------------------
    # ACCEPTANCE SIMILARITY
    # -----------------------------------
    def acceptance_similarity(self, state1, state2):

        if state1.is_accepting == state2.is_accepting:
            return 1.0

        return 0.0

    # -----------------------------------
    # TRANSITION SYMBOL SIMILARITY
    # -----------------------------------
    def symbol_similarity(self, state1, state2):

        s1 = set(state1.transitions.keys())
        s2 = set(state2.transitions.keys())

        union = s1.union(s2)

        if len(union) == 0:
            return 1.0

        intersection = s1.intersection(s2)

        return len(intersection) / len(union)

    # -----------------------------------
    # TRANSITION COUNT SIMILARITY
    # -----------------------------------
    def transition_count_similarity(self, state1, state2):

        c1 = len(state1.transitions)
        c2 = len(state2.transitions)

        maximum = max(c1, c2)

        if maximum == 0:
            return 1.0

        return 1 - (abs(c1 - c2) / maximum)

    # -----------------------------------
    # TERMINAL STATE BONUS
    # -----------------------------------
    def terminal_similarity(self, state1, state2):

        end1 = len(state1.transitions) == 0
        end2 = len(state2.transitions) == 0

        if end1 and end2:
            return 1.0

        if end1 != end2:
            return 0.0

        return 0.5

    # -----------------------------------
    # LOCAL STRUCTURAL SCORE
    # -----------------------------------
    def local_score(self, state1, state2):

        accept_score = self.acceptance_similarity(
            state1,
            state2
        )

        symbol_score = self.symbol_similarity(
            state1,
            state2
        )

        count_score = self.transition_count_similarity(
            state1,
            state2
        )

        terminal_score = self.terminal_similarity(
            state1,
            state2
        )

        # Structural similarity bonus
        structure_score = (symbol_score +count_score) / 2

        total = (
            (0.35 * accept_score) +
            (0.25 * symbol_score) +
            (0.15 * count_score) +
            (0.10 * terminal_score) +
            (0.15 * structure_score))

        return total

    # -----------------------------------
    # RECURSIVE FUTURE SIMILARITY
    # -----------------------------------
    def recursive_similarity(
        self,
        state1,
        state2,
        depth=0,
        visited=None
    ):

        if visited is None:
            visited = set()

        pair = (state1.id, state2.id)

        if pair in visited:
            return 0.5

        visited.add(pair)

        # Depth stopping
        if depth >= self.max_depth:
            return round(
                self.local_score(state1, state2),
                4
            )

        current = self.local_score(
            state1,
            state2
        )

        future_total = 0
        future_count = 0

        common_symbols = (
            set(state1.transitions.keys())
            .intersection(
                set(state2.transitions.keys())
            )
        )

        for symbol in common_symbols:

            next1 = state1.transitions[symbol]
            next2 = state2.transitions[symbol]

            future_score = self.recursive_similarity(
                next1,
                next2,
                depth + 1,
                visited.copy()
            )

            future_total += future_score
            future_count += 1

        if future_count > 0:
            future_average = (
                future_total / future_count
            )
        else:
            future_average = 0

        # Final weighted recursive score
        final_score = (
            current +
            (self.gamma * future_average)
        ) / (1 + self.gamma)

        return round(final_score, 4)

    # -----------------------------------
    # FINAL MERGE SCORE
    # -----------------------------------
    def compute_score(self, state1, state2):

        recursive_score = self.recursive_similarity(state1, state2)

        local = self.local_score(state1,state2)

        score = (
            0.70 * recursive_score +
            0.30 * local)

        if state1.is_accepting != state2.is_accepting:
            score *= 0.25

        return round(score, 4) 
