# run_noise.py - pilot: label noise in the training set (test labels stay clean)
import csv, random, multiprocessing as mp, tasks, exp_core as X
LEVELS=[0,5,10,20]
T=None
def init():
    global T; T=tasks.gen_tasks(10)
def noisy(t,p):
    if p==0: return t
    rng=random.Random(hash((t["name"],t["seed"],p))&0xffffffff) if False else random.Random(f'{t["name"]}|{t["seed"]}|{p}')
    allx=[(s,True) for s in t["pos"]]+[(s,False) for s in t["neg"]]
    pos=[];neg=[]
    for s,y in allx:
        if rng.random()<p/100: y=not y
        (pos if y else neg).append(s)
    d=dict(t); d["pos"]=pos; d["neg"]=neg; return d
def work(i):
    t0=T[i]; out=[]
    for p in LEVELS:
        t=noisy(t0,p)
        def add(name,n,b): out.append(["noise",name,t0["name"],t0["seed"],p,n,round(b,3)])
        n,b=X.run_rpni(t); add("RPNI",n,b)
        n,b=X.run_hyb(t,"edsm"); add("EDSM",n,b)
        n,b=X.run_psm_bf(t,w=(0.35,0.25,0.15,0.10,0.15),gamma=0.85,dmax=4,lam=0.70); add("PSM blue-fringe",n,b)
    return out
if __name__=="__main__":
    init(); print(len(T),"tasks",flush=True)
    rows=[]
    with mp.Pool(2,initializer=init) as pool:
        for k,rr in enumerate(pool.imap(work,range(len(T)),chunksize=1)):
            rows+=rr; print(k,flush=True)
    with open("noise_results.csv","w",newline="") as f:
        w=csv.writer(f); w.writerow(["Group","Config","Benchmark","Seed","NoisePct","Final States","Acc"]); w.writerows(rows)
    print("ok",len(rows))
