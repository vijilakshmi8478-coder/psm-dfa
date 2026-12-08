# learned.py - merge candidates with features, training-data collection, and a learned blue-fringe ranker
import numpy as np
import fastlearn as F
def fold_stats(T,lab,r,b,log):
    stack=[(r,b)]; score=0; pairs=0
    while stack:
        q1,q2=stack.pop()
        if q1==q2: continue
        pairs+=1; l1,l2=lab[q1],lab[q2]
        if l1 and l2:
            if l1!=l2: return None
            score+=1
        elif l2 and not l1: log.append((1,q1,l1)); lab[q1]=l2
        for c in (0,1):
            t2=T[q2][c]
            if t2<0: continue
            t1=T[q1][c]
            if t1<0:
                F.CNT[0]+=1; log.append((0,q1,c,-1,0)); T[q1][c]=t2; F.S[q1][c]=F.CNT[0]
            else: stack.append((t1,t2))
    return score,pairs
def tree_size(T,b):
    n=0; st=[b]; seen={b}
    while st:
        q=st.pop(); n+=1
        for t in T[q]:
            if t>=0 and t not in seen: seen.add(t); st.append(t)
    return n
NF=17
def candidates(T,lab,red,bl):
    """all compatible (r,b) with raw features; returns list of dicts"""
    out=[]
    nred=len(red); nbl=len(bl)
    for b in bl:
        tsz=tree_size(T,b); cs=[]
        for r in red:
            log=[]; F.redirect(T,red,b,r,log); res=fold_stats(T,lab,r,b,log); F.undo(T,lab,log)
            if res is None: continue
            sc,pairs=res
            loc=F.local(T,lab,r,b); rc=F.rec(T,lab,r,b,0,frozenset()); ps=round(F.LAM*rc+(1-F.LAM)*loc,4)
            acc=1.0 if (lab[r]==1)==(lab[b]==1) else 0.0
            s1=[c for c in (0,1) if T[r][c]>=0]; s2=[c for c in (0,1) if T[b][c]>=0]
            u=set(s1)|set(s2); ts=1.0 if not u else len(set(s1)&set(s2))/len(u)
            c1,c2=len(s1),len(s2); m=max(c1,c2); tc=1.0 if m==0 else 1-abs(c1-c2)/m
            cs.append(dict(r=r,b=b,sc=sc,pairs=pairs,ps=ps,rc=rc,loc=loc,acc=acc,ts=ts,tc=tc,tsz=tsz))
        if cs:
            mx=max(c["sc"] for c in cs); mp=max(c["ps"] for c in cs)
            ss=sorted((c["sc"] for c in cs),reverse=True); second=ss[1] if len(ss)>1 else 0
            for c in cs: c.update(mx=mx,mp=mp,second=second,ncand=len(cs),nred=nred,nbl=nbl)
        out.append((b,cs))
    return out
def vec(c):
    return [c["sc"],c["pairs"],c["sc"]/max(c["pairs"],1),c["ps"],c["rc"],c["loc"],c["acc"],c["ts"],c["tc"],
            c["sc"]-c["mx"],c["ps"]-c["mp"],c["sc"]-c["second"],c["ncand"],c["nred"],c["nbl"],c["tsz"],c["sc"]/max(c["mx"],1)]
def run(pos,neg,model=None,collect=None,tgt_fn=None,tau=None):
    """EDSM-style blue-fringe on the augmented tree. model: scorer(list of vec)->probs; else EDSM evidence. collect: list to append (vec,label)."""
    T,lab=F.build(pos,neg); red=[0]
    tgt=None
    if collect is not None: tgt=tgt_fn(T)
    while True:
        bl=sorted(F.blues(T,red))
        if not bl: break
        groups=candidates(T,lab,red,bl)
        promote=None; allc=[]
        for b,cs in groups:
            if not cs: promote=b;break
            allc+=cs
        if promote is not None: red.append(promote); continue
        if collect is not None:
            for c in allc: collect.append((vec(c),int(tgt[c["r"]]==tgt[c["b"]])))
        if model is None: best=max(allc,key=lambda c:(c["sc"],-c["r"],-c["b"]))
        else:
            p=model(np.array([vec(c) for c in allc]))
            i=int(np.argmax(p)); best=allc[i]
            if tau is not None and p[i]<tau:
                red.append(best["b"]); continue   # no candidate is trusted: promote that blue state
        r,b=best["r"],best["b"]; log=[]; F.redirect(T,red,b,r,log); F.fold(T,lab,r,b,log,True)
    return T,lab
