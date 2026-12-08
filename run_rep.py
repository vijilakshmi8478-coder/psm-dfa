# run_rep.py - repeated observations: every training string is observed m=3 times, each observation's label flipped
# independently with probability p.  Test labels clean.  New seeds 31-40 (100 tasks).
import csv, os, zlib, random, multiprocessing as mp, tasks
import run_noise3 as R3, edsm_bluefringe as E
M=3
def observe(t,p,seed):
    rng=random.Random(seed); obs=[]
    for s,y in [(s,True) for s in t["pos"]]+[(s,False) for s in t["neg"]]:
        for _ in range(M): obs.append((s,(not y) if rng.random()<p/100 else y))
    return obs
def majority(obs):
    c={}
    for s,y in obs: c.setdefault(s,[0,0])[0 if y else 1]+=1
    pos=[s for s,(a,b) in c.items() if a>b]; neg=[s for s,(a,b) in c.items() if b>a]
    return pos,neg
def raw(obs): return [s for s,y in obs if y],[s for s,y in obs if not y]
def strict(name,pos,neg):
    if name=="EDSM": a,_=E.learn(pos,neg); return len(a),(lambda s:E.accepts(a,s))
    return R3.run_learner(name,0,pos,neg)
def sel_maj(name,pos,neg,seed):
    return R3.select(name,pos,neg,seed)
def sel_counts(obs,seed):
    strs=sorted({s for s,_ in obs}); rng=random.Random(seed); rng.shuffle(strs)
    k=int(.7*len(strs)); tr=set(strs[:k]); a=[o for o in obs if o[0] in tr]; b=[o for o in obs if o[0] not in tr]
    P,Q=majority(b); best=None
    for rho in R3.RHOS:
        rp,rn=raw(a); n,acc=R3.edsm_tol(rp,rn,rho); v=R3.bacc_lists(acc,P,Q)
        if best is None or v>best[0]+1e-9: best=(v,rho)
    return best[1]
T=None
def init():
    global T
    old={(t["name"],t["seed"]) for t in tasks.gen_tasks(30)}
    T=[t for t in tasks.gen_tasks(40) if (t["name"],t["seed"]) not in old]
def work(i):
    t0=T[i]; out=[]
    for p in (10,20,30):
        key=f'{t0["name"]}|{t0["seed"]}|{p}'
        obs=observe(t0,p,zlib.crc32(key.encode()))
        pos,neg=majority(obs)
        def add(nm,n,acc,par=0): out.append(["rep",nm,t0["name"],t0["seed"],p,n,round(tasks.bacc(acc,t0["test"]),3),par])
        for nm in ("RPNI-tol","PSM-BF-tol","EDSM"):
            n,acc=strict(nm,pos,neg); add(nm.replace("-tol","")+" majority-vote",n,acc)
        rho=sel_maj("PSM-BF-tol",pos,neg,zlib.crc32((key+"a").encode())); n,acc=R3.run_learner("PSM-BF-tol",rho,pos,neg); add("PSM-BF tolerant (majority data)",n,acc,rho)
        rho=sel_maj("RPNI-tol",pos,neg,zlib.crc32((key+"b").encode())); n,acc=R3.run_learner("RPNI-tol",rho,pos,neg); add("RPNI tolerant (majority data)",n,acc,rho)
        rho=sel_counts(obs,zlib.crc32((key+"c").encode())); rp,rn=raw(obs); n,acc=R3.edsm_tol(rp,rn,rho); add("EDSM evidence counts (tolerant)",n,acc,rho)
    return out
if __name__=="__main__":
    init();H=["Group","Config","Benchmark","Seed","NoisePct","Final States","Acc","Param"];rows=[]
    with mp.Pool(max(1,min(6,(os.cpu_count() or 2)-1)),initializer=init) as pool:
        for k,rr in enumerate(pool.imap_unordered(work,range(len(T)),chunksize=1)):
            rows+=rr;print(k+1,flush=True)
    with open("rep_results.csv","w",newline="") as f:
        w=csv.writer(f);w.writerow(H);w.writerows(rows)
    print("ALL DONE")
