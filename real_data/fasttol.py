# fasttol.py - fast noise-tolerant EDSM (label counts per state, majority label, conflicts tolerated up to rho)
import fastlearn as F
def lab_of(c): return 1 if c[0]>c[1] else -1 if c[1]>c[0] else 0
def build_counts(pos,neg):
    T,lab=F.build([],None); C=[[0,0]]
    import fastlearn
    cnt=F.CNT
    def ins(s,k):
        q=0
        for ch in s:
            c=F.AL.index(ch)
            if T[q][c]<0:
                T.append([-1]*F.K); C.append([0,0]); F.S.append([0]*F.K); T[q][c]=len(T)-1; F.CNT[0]+=1; F.S[q][c]=F.CNT[0]
            q=T[q][c]
        C[q][k]+=1
    for s in pos: ins(s,0)
    for s in neg: ins(s,1)
    return T,C
def fold_tol(T,C,r,b,log):
    stack=[(r,b)]; agree=conf=0
    while stack:
        q1,q2=stack.pop()
        if q1==q2: continue
        l1,l2=lab_of(C[q1]),lab_of(C[q2])
        if l1 and l2:
            if l1==l2: agree+=1
            else: conf+=1
        log.append((2,q1,C[q1][0],C[q1][1])); C[q1][0]+=C[q2][0]; C[q1][1]+=C[q2][1]
        for c in range(F.K):
            t2=T[q2][c]
            if t2<0: continue
            t1=T[q1][c]
            if t1<0:
                F.CNT[0]+=1; log.append((0,q1,c,-1,0)); T[q1][c]=t2; F.S[q1][c]=F.CNT[0]
            else: stack.append((t1,t2))
    return agree,conf
def undo_tol(T,C,log):
    for e in reversed(log):
        if e[0]==0: T[e[1]][e[2]]=e[3]; F.S[e[1]][e[2]]=e[4]
        else: C[e[1]]=[e[2],e[3]]
def edsm_tol(pos,neg,rho):
    T,C=build_counts(pos,neg); red=[0]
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
                cand.append((agree-conf,-r,-b,r,b))
            if not cand: promote=b;break
            opts+=cand
        if promote is not None: red.append(promote); continue
        _,_,_,r,b=max(opts); log=[]; F.redirect(T,red,b,r,log); fold_tol(T,C,r,b,log)
    lab=[lab_of(c) for c in C]
    return T,lab
