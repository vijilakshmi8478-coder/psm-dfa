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
rules={3:lambda s:s.endswith('ab'),4:lambda s:s.startswith('ab'),5:lambda s:'abb' in s,6:lambda s:len(s)%2==0,
7:lambda s:s.count('a')%2==1,8:lambda s:'bb' not in s,9:lambda s:s[0]==s[-1],10:lambda s:s.count('a')==2,2:lambda s:s.endswith('ab')}
for i in range(1,11):
    pos,neg=load_dataset(f'benchmark_datasets/benchmark{i}.txt')
    r=rules.get(i)
    ok=None if r is None else (all(r(s) for s in pos) and not any(r(s) for s in neg))
    psm=run(RecursiveMerger,pos,neg);rp=run(RPNIMerger,pos,neg)
    print(f"B{i}: |S+|={len(pos)} |S-|={len(neg)} len {min(map(len,pos+neg))}-{max(map(len,pos+neg))} rule_ok={ok} PSM(orig,red,acc,rej)={psm[:4]} RPNI={rp[:4]} acc={psm[4]}/{rp[4]}")
