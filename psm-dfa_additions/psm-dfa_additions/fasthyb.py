# fasthyb.py - evidence-gated hybrid: EDSM-style evidence ranking when a merge has >= tau agreeing labelled pairs, PSM ranking otherwise.
import fastlearn as F, fasttol as FT
class LV:
    def __init__(s,C): s.C=C
    def __getitem__(s,q): return FT.lab_of(s.C[q])
def edsm_hyb(pos,neg,rho,tau):
    T,C=FT.build_counts(pos,neg); red=[0]; L=LV(C)
    while True:
        F.chk()
        bl=sorted(F.blues(T,red))
        if not bl: break
        opts=[];promote=None
        for b in bl:
            cand=[]
            for r in red:
                log=[]; F.redirect(T,red,b,r,log)
                agree,conf=FT.fold_tol(T,C,r,b,log); FT.undo_tol(T,C,log)
                if conf>rho*(agree+conf)+1e-9 or (conf>0 and agree<=conf):
                    continue
                if agree>=tau: key=(1,agree-conf)
                else: key=(0,F.psm(T,L,r,b))
                cand.append((key,-r,-b,r,b))
            if not cand: promote=b;break
            opts+=cand
        if promote is not None: red.append(promote); continue
        _,_,_,r,b=max(opts); log=[]; F.redirect(T,red,b,r,log); FT.fold_tol(T,C,r,b,log)
    return T,[FT.lab_of(c) for c in C]
