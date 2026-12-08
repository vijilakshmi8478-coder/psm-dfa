# Two variants of tolerant EDSM used as controls for the selector: B = opposite tie-break, C = random tie-break.
import random,fastlearn as F
from fasttol import build_counts,fold_tol,undo_tol,lab_of
def edsm_tol_var(pos,neg,rho,mode):
    T,C=build_counts(pos,neg); red=[0]; rng=random.Random(len(pos)*1009+len(neg)*31+int(rho*100)+(7 if mode=="C" else 0))
    while True:
        F.chk()
        bl=sorted(F.blues(T,red))
        if not bl: break
        opts=[];promote=None
        for b in bl:
            cand=[]
            for r in red:
                log=[]; F.redirect(T,red,b,r,log)
                agree,conf=fold_tol(T,C,r,b,log); undo_tol(T,C,log)
                if conf>rho*(agree+conf)+1e-9 or (conf>0 and agree<=conf): continue
                cand.append((agree-conf,(r,b) if mode=="B" else (rng.random(),0),r,b))
            if not cand: promote=b;break
            opts+=cand
        if promote is not None: red.append(promote); continue
        _,_,r,b=max(opts,key=lambda x:(x[0],x[1])); log=[]; F.redirect(T,red,b,r,log); fold_tol(T,C,r,b,log)
    return T,[lab_of(c) for c in C]
