import os,io,contextlib
from dataset_loader import load_dataset
from pta import PTA
from cleanup import DFACleanup
from recursive_merging import RecursiveMerger
from rpni_merging import RPNIMerger
from accuracy import AccuracyEvaluator
def run(M,pos,neg):
    b=io.StringIO()
    with contextlib.redirect_stdout(b):
        p=PTA();p.build_pta(pos);o=len(p.states);m=M(p);p=m.run(neg);DFACleanup().remove_unreachable_states(p)
        a=AccuracyEvaluator(p).evaluate(pos,neg)
    return o,len(p.states),m.accepted_merges,m.rejected_merges,a['accuracy']
rules={}
for i in range(1,11):
    pos,neg=load_dataset(f'hard_datasets/hard{i}.txt')
    r=rules.get(i)
    ok=None if r is None else (all(r(s) for s in pos) and not any(r(s) for s in neg))
    psm=run(RecursiveMerger,pos,neg);rp=run(RPNIMerger,pos,neg)
    print(f"H{i}: |S+|={len(pos)} |S-|={len(neg)} len {min(map(len,pos+neg))}-{max(map(len,pos+neg))} rule_ok={ok} PSM(orig,red,acc,rej)={psm[:4]} RPNI={rp[:4]} acc={psm[4]}/{rp[4]}")
