# fastbs.py - BLUE* (Sebban, Janodet, Tantini) and an RPNI*-style learner, re-implemented from the published description.
# Both use the one-sided test on the error proportion before/after a merge (normal approximation).
#  error count of a labelled tree = sum over states of min(#pos, #neg)   (strings that disagree with the majority label of their state)
import math
from statistics import NormalDist
import fastlearn as F, fasttol as FT
ND=NormalDist()
DELTA=0.10   # second-order risk parameter of BLUE* (our choice; the published text leaves it to the user)
def U(alpha): return ND.inv_cdf(1-alpha)
def fold_bs(T,C,r,b,log):
    """fold b into r, return (change in error count, number of states removed)."""
    stack=[(r,b)]; dE=0; gained=0
    while stack:
        q1,q2=stack.pop()
        if q1==q2: continue
        gained+=1
        a=C[q1]; c=C[q2]
        dE+=min(a[0]+c[0],a[1]+c[1])-min(a[0],a[1])-min(c[0],c[1])
        log.append((2,q1,a[0],a[1])); C[q1][0]+=c[0]; C[q1][1]+=c[1]
        for ch in (0,1):
            t2=T[q2][ch]
            if t2<0: continue
            t1=T[q1][ch]
            if t1<0: F.CNT[0]+=1; log.append((0,q1,ch,-1,0)); T[q1][ch]=t2; F.S[q1][ch]=F.CNT[0]
            else: stack.append((t1,t2))
    return dE,gained
def test(E,dE,N,alpha):
    """returns (accept, T statistic, sd, p_hat). Normal test used only if N p>5 and N q>5; otherwise no increase of errors is allowed."""
    p1=E/N; p2=(E+dE)/N; p=(p1+p2)/2; q=1-p
    pc=min(max(p,0.5/N),1-0.5/N); sd=math.sqrt(2*pc*(1-pc)/N); T=(p2-p1)/sd
    valid=(N*p>5 and N*q>5)
    acc=(T<=U(alpha)) if valid else (dE<=0)
    if not valid and dE>0: T=max(T,U(alpha)+1e-9)
    return acc,T,sd
def beta(alpha,sd): return ND.cdf(U(alpha)-DELTA/sd)
def blue_star(pos,neg,alpha):
    T,C=FT.build_counts(pos,neg); N=len(pos)+len(neg); red=[0]
    E=sum(min(c[0],c[1]) for c in C)
    while True:
        F.chk()
        bl=sorted(F.blues(T,red))
        if not bl: break
        opts=[]; prom=[]
        for b in bl:
            cand=[]; risk=0.0
            for r in red:
                log=[]; F.redirect(T,red,b,r,log)
                dE,g=fold_bs(T,C,r,b,log); FT.undo_tol(T,C,log)
                acc,t,sd=test(E,dE,N,alpha)
                if acc: cand.append((beta(alpha,sd)/max(g,1),r,b,dE))
                else: risk=max(risk,1-ND.cdf(t))
            if not cand: prom.append((risk,b))
            else: opts+=cand
        if prom: red.append(min(prom)[1]); continue
        _,r,b,dE=min(opts,key=lambda o:(o[0],o[1],o[2])); log=[]; F.redirect(T,red,b,r,log); fold_bs(T,C,r,b,log); E+=dE
    return T,[FT.lab_of(c) for c in C]
def rpni_star(pos,neg,alpha):
    T,C=FT.build_counts(pos,neg); N=len(pos)+len(neg); red=[0]
    E=sum(min(c[0],c[1]) for c in C)
    while True:
        F.chk()
        bl=F.blues(T,red)
        if not bl: break
        b=bl[0]; done=False
        for r in list(red):
            log=[]; F.redirect(T,red,b,r,log)
            dE,g=fold_bs(T,C,r,b,log)
            if test(E,dE,N,alpha)[0]: E+=dE; done=True; break
            FT.undo_tol(T,C,log)
        if not done: red.append(b)
    return T,[FT.lab_of(c) for c in C]
