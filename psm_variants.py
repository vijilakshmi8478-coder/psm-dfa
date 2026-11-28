# psm_variants.py
# Score-guided variants that keep the red/blue structure of RPNI and use the PSM-DFA
# predictive score only to choose among red/blue candidate pairs.
from rpni_merging import RPNIMerger
from recursive_scoring import RecursiveScorer


class PSMRedBlue(RPNIMerger):
    """Blue states in BFS order (as RPNI); the red states are tried in order of decreasing PSM score."""

    def run(self, negative_samples):
        scorer = RecursiveScorer()
        self.initialize_sets()
        while self.blue_ids:
            blue_id = self.blue_ids.pop(0)
            if blue_id not in self.pta.states:
                continue
            blue = self.pta.states[blue_id]
            cands = []
            for k, rid in enumerate(self.red_ids):
                red = self.pta.states.get(rid)
                if red is None or red.is_accepting != blue.is_accepting:
                    continue
                cands.append((-scorer.compute_score(red, blue), k, rid))
            cands.sort()
            merged = False
            for _, _, rid in cands:
                if self.try_merge(rid, blue_id, negative_samples):
                    merged = True
                    self.update_blue()
                    break
            if not merged:
                if blue_id in self.pta.states:
                    self.red_ids.append(blue_id)
                self.update_blue()
        return self.pta


class PSMBlueFringe(RPNIMerger):
    """Blue-Fringe style: all (red, blue) pairs are ranked by PSM score, the best is tried first;
    a blue state with no remaining candidate is promoted to red."""

    def run(self, negative_samples):
        scorer = RecursiveScorer()
        self.initialize_sets()
        rejected = set()
        while self.blue_ids:
            states = self.pta.states
            promote = None
            for b in self.blue_ids:
                if b not in states:
                    continue
                free = [r for r in self.red_ids if r in states
                        and states[r].is_accepting == states[b].is_accepting
                        and (r, b) not in rejected]
                if not free:
                    promote = b
                    break
            if promote is not None:
                self.red_ids.append(promote)
                self.update_blue()
                continue
            best = None
            for b in self.blue_ids:
                if b not in states:
                    continue
                for r in self.red_ids:
                    if r not in states or (r, b) in rejected:
                        continue
                    if states[r].is_accepting != states[b].is_accepting:
                        continue
                    sc = scorer.compute_score(states[r], states[b])
                    if best is None or sc > best[0]:
                        best = (sc, r, b)
            if best is None:
                break
            _, r, b = best
            if self.try_merge(r, b, negative_samples):
                self.update_blue()
            else:
                rejected.add((r, b))
        return self.pta
