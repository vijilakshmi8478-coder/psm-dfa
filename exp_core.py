# exp_core.py - shared runners for the sensitivity / hybrid experiments
import io, contextlib, random, time
import psm_variants, tasks, hybrid
from recursive_scoring import RecursiveScorer
from run_experiments import run_family
from rpni_merging import RPNIMerger
from psm_variants import PSMBlueFringe
import edsm_bluefringe as E

class ParamScorer(RecursiveScorer):
    def __init__(self, w=(0.35,0.25,0.15,0.10,0.15), gamma=0.85, dmax=4, lam=0.70, mode="psm", seed=0):
        super().__init__(gamma, dmax); self.w, self.lam, self.mode = w, lam, mode; self.rng = random.Random(seed)
    def local_score(self, a, b):
        ac = self.acceptance_similarity(a, b); ts = self.symbol_similarity(a, b); tc = self.transition_count_similarity(a, b)
        tm = self.terminal_similarity(a, b); ss = (ts + tc) / 2; w = self.w
        return w[0]*ac + w[1]*ts + w[2]*tc + w[3]*tm + w[4]*ss
    def compute_score(self, a, b):
        if self.mode == "const": return 0.0
        if self.mode == "random": return self.rng.random()
        return round(self.lam * self.recursive_similarity(a, b) + round(1 - self.lam, 10) * self.local_score(a, b), 4)

def run_psm_bf(t, **kw):
    psm_variants.RecursiveScorer = lambda: ParamScorer(**kw)
    with contextlib.redirect_stdout(io.StringIO()):
        n, m, acc = run_family(PSMBlueFringe, t["pos"], t["neg"])
    return n, tasks.bacc(acc, t["test"])

def run_rpni(t):
    with contextlib.redirect_stdout(io.StringIO()):
        n, m, acc = run_family(RPNIMerger, t["pos"], t["neg"])
    return n, tasks.bacc(acc, t["test"])

def run_hyb(t, mode, K=10.0):
    a = hybrid.learn(t["pos"], t["neg"], mode, K=K)
    return len(a), tasks.bacc(lambda s: E.accepts(a, s), t["test"])
