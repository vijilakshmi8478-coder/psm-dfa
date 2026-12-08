# targets.py - target DFAs (generic (trans,acc) form over alphabet "ab"), minimisation, and task generation
import random, math, zlib
from scale_probe import random_dfa, dfa_accepts, minimal_size
def from_sig(init, step, acc):
    ids={init:0}; order=[init]; trans=[]; i=0
    while i<len(order):
        s=order[i]; row=[]
        for ch in "ab":
            t=step(s,ch)
            if t not in ids: ids[t]=len(order); order.append(t)
            row.append(ids[t])
        trans.append(row); i+=1
    return trans,[bool(acc(s)) for s in order]
def no_run(k): return from_sig(0,lambda s,c:(s+1 if c=="a" else 0) if s<k else k,lambda s:s<k) if False else from_sig(0,lambda s,c:k if s>=k else (s+1 if c=="a" else 0),lambda s:s<k)
def mod_a(m): return from_sig(0,lambda s,c:(s+1)%m if c=="a" else s,lambda s:s==0)
def mod_ab(m1,m2): return from_sig((0,0),lambda s,c:((s[0]+1)%m1,s[1]) if c=="a" else (s[0],(s[1]+1)%m2),lambda s:s==(0,0))
def ends(p):
    def step(s,c):
        t=p[:s]+c
        while t and not p.startswith(t): t=t[1:]
        return len(t)
    return from_sig(0,step,lambda s:s==len(p))
def changes(cmax):
    def step(s,c):
        last,k=s
        if last is None: return (c,0)
        if k>cmax: return (last,k)
        return (c,k+(c!=last)) if k+(c!=last)<=cmax else (c,cmax+1)
    return from_sig((None,0),step,lambda s:s[1]<=cmax)
def minimize(dfa):
    trans,acc=dfa; n=len(trans); part={q:int(acc[q]) for q in range(n)}
    while True:
        sig={q:(part[q],part[trans[q][0]],part[trans[q][1]]) for q in range(n)}
        ids={}; new={q:ids.setdefault(sig[q],len(ids)) for q in range(n)}
        if len(set(new.values()))==len(set(part.values())): break
        part=new
    cls=new; k=len(set(cls.values())); ct=[[0,0] for _ in range(k)]; ca=[False]*k
    for q in range(n):
        ca[cls[q]]=acc[q]
        for c in (0,1): ct[cls[q]][c]=cls[trans[q][c]]
    return ct,ca,cls[0]
FAM={ # name -> constructor, nominal states
 "norun4":(lambda:no_run(4)),"norun7":(lambda:no_run(7)),"moda5":(lambda:mod_a(5)),"moda10":(lambda:mod_a(10)),
 "modab3":(lambda:mod_ab(3,3)),"modab4":(lambda:mod_ab(4,4)),"ends_abab":(lambda:ends("abab")),"ends_ababab":(lambda:ends("ababab")),
 "chg4":(lambda:changes(4)),"chg8":(lambda:changes(8))}
def random_target(n,seed):
    rng=random.Random(seed)
    while True:
        d=random_dfa(n,rng)
        if minimal_size(d)>=n-1: return d
def make_task(dfa,N,seed,Lmax):
    rng=random.Random(seed)
    def draw(k,excl=()):
        out=set()
        while len(out)<k:
            L=rng.randint(1,Lmax); s="".join(rng.choice("ab") for _ in range(L))
            if s not in excl: out.add(s)
        return sorted(out)
    tr=draw(N); te=draw(3000,set(tr)); lab=lambda s:dfa_accepts(dfa,s)
    return dict(pos=[s for s in tr if lab(s)],neg=[s for s in tr if not lab(s)],test=[(s,lab(s)) for s in te])
