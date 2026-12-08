# absgen.py - Abbadingo-style tasks: random DFA (binary alphabet), ~n states after minimisation, training strings of length <= 2*depth+3.
import random, math
def rand_dfa(n,rng):
    while True:
        m=int(n*5/4)
        T=[[rng.randrange(m),rng.randrange(m)] for _ in range(m)]; acc=[rng.random()<.5 for _ in range(m)]
        seen={0};st=[0]
        while st:
            q=st.pop()
            for t in T[q]:
                if t not in seen: seen.add(t);st.append(t)
        # minimise by partition refinement on reachable states
        R=sorted(seen); cls={q:int(acc[q]) for q in R}
        while True:
            sig={q:(cls[q],cls[T[q][0]],cls[T[q][1]]) for q in R}; ids={}
            new={q:ids.setdefault(sig[q],len(ids)) for q in R}
            if len(ids)==len(set(cls.values())): break
            cls=new
        k=len(set(cls.values()))
        if 0.8*n<=k<=1.2*n: return T,acc,k
def depth(T,acc):
    d={0:0};fr=[0]
    while fr:
        nx=[]
        for q in fr:
            for t in T[q]:
                if t not in d: d[t]=d[q]+1;nx.append(t)
        fr=nx
    return max(d.values())
def run(T,acc,s):
    q=0
    for ch in s: q=T[q][0 if ch=="a" else 1]
    return acc[q]
def make(n,N,seed,ntest=1000):
    rng=random.Random(seed); T,acc,k=rand_dfa(n,rng); L=2*depth(T,acc)+3
    def draw(m):
        S=set()
        while len(S)<m: l=rng.randint(0,L); S.add("".join(rng.choice("ab") for _ in range(l)))
        return sorted(S)
    tr=draw(N); S=set(tr); te=[]
    while len(te)<ntest:
        s="".join(rng.choice("ab") for _ in range(rng.randint(0,L)))
        if s not in S: te.append(s)
    pos=[s for s in tr if run(T,acc,s)]; neg=[s for s in tr if not run(T,acc,s)]
    return dict(n=k,pos=pos,neg=neg,test=[(s,run(T,acc,s)) for s in te],L=L)
