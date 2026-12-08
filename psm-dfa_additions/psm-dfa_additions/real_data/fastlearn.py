# fastlearn.py - array-based RPNI / EDSM / PSM blue-fringe with undo log (no deepcopy). Binary alphabet "ab".
import sys,time
DEADLINE=[None]
def chk():
    if DEADLINE[0] is not None and time.time()>DEADLINE[0]: raise TimeoutError
sys.setrecursionlimit(10000)
W=(0.35,0.25,0.15,0.10,0.15); GAMMA=0.85; DMAX=4; LAM=0.70
S=[]
AL="ab"; K=2
def setalpha(a):
    global AL,K
    AL=a; K=len(a)
def build(pos,neg=None):
    global S
    T=[[-1]*K]; lab=[0]; S=[[0]*K]; cnt=[0]
    def ins(s,val):
        q=0
        for ch in s:
            c=AL.index(ch)
            if T[q][c]<0: T.append([-1]*K); lab.append(0); S.append([0]*K); T[q][c]=len(T)-1; cnt[0]+=1; S[q][c]=cnt[0]
            q=T[q][c]
        lab[q]=val
    global CNT
    CNT=cnt
    for s in pos: ins(s,1)
    if neg is not None:
        for s in neg: ins(s,-1)
    return T,lab
def undo(T,lab,log):
    for e in reversed(log):
        if e[0]==0: T[e[1]][e[2]]=e[3]; S[e[1]][e[2]]=e[4]
        else: lab[e[1]]=e[2]
def fold(T,lab,r,b,log,aug):
    """merge b into r; returns score, or None on conflict. aug: EDSM labelled (1/-1/0); else positives-only (acc 0/1)."""
    stack=[(r,b)]; score=0
    while stack:
        q1,q2=stack.pop()
        if q1==q2: continue
        l1,l2=lab[q1],lab[q2]
        if aug:
            if l1 and l2:
                if l1!=l2: return None
                score+=1
            elif l2 and not l1: log.append((1,q1,l1)); lab[q1]=l2
        else:
            if l2 and not l1: log.append((1,q1,l1)); lab[q1]=1
        for c in range(K):
            t2=T[q2][c]
            if t2<0: continue
            t1=T[q1][c]
            if t1<0: CNT[0]+=1; log.append((0,q1,c,-1,0)); T[q1][c]=t2; S[q1][c]=CNT[0]
            else: stack.append((t1,t2))
    return score
def redirect(T,red,b,r,log):
    for q in red:
        for c in range(K):
            if T[q][c]==b: log.append((0,q,c,b,S[q][c])); T[q][c]=r
def blues(T,red):
    rs=set(red); seen=set(); out=[]
    for q in red:
        for c in sorted(range(K),key=lambda c:S[q][c]):
            t=T[q][c]
            if t>=0 and t not in rs and t not in seen: seen.add(t); out.append(t)
    return out
def reach(T):
    seen={0}; st=[0]
    while st:
        q=st.pop()
        for t in T[q]:
            if t>=0 and t not in seen: seen.add(t); st.append(t)
    return seen
def neg_ok(T,lab,neg,budget=0):
    c=0
    for s in neg:
        q=0
        for ch in s:
            q=T[q][AL.index(ch)]
            if q<0: break
        if q>=0 and lab[q]==1:
            c+=1
            if c>budget: return False
    return True
# ---------------- PSM score ----------------
def local(T,lab,a,b):
    acc=1.0 if (lab[a]==1)==(lab[b]==1) else 0.0
    s1=[c for c in range(K) if T[a][c]>=0]; s2=[c for c in range(K) if T[b][c]>=0]
    u=set(s1)|set(s2); ts=1.0 if not u else len(set(s1)&set(s2))/len(u)
    c1,c2=len(s1),len(s2); m=max(c1,c2); tc=1.0 if m==0 else 1-abs(c1-c2)/m
    e1,e2=c1==0,c2==0; tm=1.0 if (e1 and e2) else (0.0 if e1!=e2 else 0.5)
    ss=(ts+tc)/2
    return W[0]*acc+W[1]*ts+W[2]*tc+W[3]*tm+W[4]*ss
def rec(T,lab,a,b,d,vis):
    pair=(a,b)
    if pair in vis: return 0.5
    vis=vis|{pair}
    cur=local(T,lab,a,b)
    if d>=DMAX: return round(cur,4)
    tot=0.0;n=0
    for c in range(K):
        x,y=T[a][c],T[b][c]
        if x>=0 and y>=0: tot+=rec(T,lab,x,y,d+1,vis); n+=1
    fut=tot/n if n else 0
    return round((cur+GAMMA*fut)/(1+GAMMA),4)
def psm(T,lab,a,b):
    return round(LAM*rec(T,lab,a,b,0,frozenset())+round(1-LAM,10)*local(T,lab,a,b),4)
# ---------------- learners ----------------
def rpni(pos,neg,rho=0):
    budget=int(rho*len(neg)); T,lab=build(pos); red=[0]
    while True:
        bl=blues(T,red)
        if not bl: break
        b=bl[0]; done=False
        for r in list(red):
            if lab[r]!=lab[b]: continue
            log=[]; redirect(T,red,b,r,log)
            if fold(T,lab,r,b,log,False) is not None and neg_ok(T,lab,neg,budget): done=True;break
            undo(T,lab,log)
        if not done: red.append(b)
    return T,lab
def psm_bf(pos,neg,rho=0):
    budget=int(rho*len(neg)); T,lab=build(pos); red=[0]; rejected=set()
    while True:
        chk()
        bl=blues(T,red)
        if not bl: break
        promote=None
        for b in bl:
            if not any(lab[r]==lab[b] and (r,b) not in rejected for r in red): promote=b;break
        if promote is not None: red.append(promote); continue
        best=None
        for b in bl:
            for r in red:
                if lab[r]!=lab[b] or (r,b) in rejected: continue
                sc=psm(T,lab,r,b)
                if best is None or sc>best[0]: best=(sc,r,b)
        _,r,b=best; log=[]; redirect(T,red,b,r,log)
        if fold(T,lab,r,b,log,False) is not None and neg_ok(T,lab,neg,budget): pass
        else: undo(T,lab,log); rejected.add((r,b))
    return T,lab
def edsm(pos,neg,mode='edsm'):
    T,lab=build(pos,neg); red=[0]
    while True:
        chk()
        bl=sorted(blues(T,red))
        if not bl: break
        opts=[];promote=None
        for b in bl:
            c=[]
            for r in red:
                log=[]; redirect(T,red,b,r,log); sc=fold(T,lab,r,b,log,True); undo(T,lab,log)
                if sc is not None:
                    key=sc if mode=='edsm' else ((sc,psm(T,lab,r,b)) if mode=='h1' else (psm(T,lab,r,b),sc))
                    c.append((key,-r,-b,r,b))
            if not c: promote=b;break
            opts+=c
        if promote is not None: red.append(promote); continue
        _,_,_,r,b=max(opts,key=lambda o:(o[0],o[1],o[2])); log=[]; redirect(T,red,b,r,log); fold(T,lab,r,b,log,True)
    return T,lab
def accepts(T,lab,s):
    q=0
    for ch in s:
        q=T[q][AL.index(ch)]
        if q<0: return False
    return lab[q]==1
def nstates(T,lab,aug=False):
    R=reach(T)
    if not aug: return len(R)
    live={q for q in R if lab[q]==1}; ch=True
    while ch:
        ch=False
        for q in R:
            if q not in live and any(t>=0 and t in live for t in T[q]): live.add(q);ch=True
    if 0 not in live: return 1
    return len({q for q in R if q in live})
