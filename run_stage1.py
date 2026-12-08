# run_stage1.py - confirmatory run on NEW seeds (31-40 per benchmark, not used in the pilots).
# Decision rule fixed before running: continue if PSM-BF-tol >= best tolerant/threshold EDSM variant at 10% and 20% noise
# (Wilcoxon p<0.05) and not more than 1 point worse at 0% noise.
import csv, os, zlib, random, multiprocessing as mp, tasks, run_noise as N
import run_noise3 as R3, edsm_thr as ET, edsm_bluefringe as E
GRIDS={"RPNI-tol":R3.RHOS,"PSM-BF-tol":R3.RHOS,"EDSM-tol":R3.RHOS,"EDSM-thr":[0,1,2]}
def learn(name,par,pos,neg):
    if name=="EDSM-thr":
        if par==0: a,_=E.learn(pos,neg)
        else: a=ET.learn_thr(pos,neg,par)
        return len(a),(lambda s:E.accepts(a,s))
    return R3.run_learner(name,par,pos,neg)
def select(name,pos,neg,seed):
    rng=random.Random(seed);P=pos[:];Q=neg[:];rng.shuffle(P);rng.shuffle(Q)
    kp=max(1,int(.7*len(P)));kq=max(1,int(.7*len(Q)));best=None
    for par in GRIDS[name]:
        n,acc=learn(name,par,P[:kp],Q[:kq]);v=R3.bacc_lists(acc,P[kp:],Q[kq:])
        if best is None or v>best[0]+1e-9:best=(v,par)
    return best[1]
T=None
def init():
    global T
    old={(t["name"],t["seed"]) for t in tasks.gen_tasks(30)}
    T=[t for t in tasks.gen_tasks(40) if (t["name"],t["seed"]) not in old]
    keep={}; T2=[]
    for t in T:
        keep[t["name"]]=keep.get(t["name"],0)+1
        if keep[t["name"]]<=10: T2.append(t)
    T=T2
def work(i):
    t0=T[i];out=[]
    for p in (0,5,10,20):
        t=N.noisy(t0,p)
        for name in GRIDS:
            sd=zlib.crc32(f'{t0["name"]}|{t0["seed"]}|{p}|{name}'.encode())
            par=select(name,t["pos"],t["neg"],sd)
            n,acc=learn(name,par,t["pos"],t["neg"])
            out.append(["stage1",name,t0["name"],t0["seed"],p,n,round(tasks.bacc(acc,t["test"]),3),par])
        for name,par in (("RPNI",0),("PSM-BF",0)):
            n,acc=learn("RPNI-tol" if name=="RPNI" else "PSM-BF-tol",0,t["pos"],t["neg"])
            out.append(["stage1",name+" strict",t0["name"],t0["seed"],p,n,round(tasks.bacc(acc,t["test"]),3),0])
    return out
if __name__=="__main__":
    init();H=["Group","Config","Benchmark","Seed","NoisePct","Final States","Acc","Param"]
    rows=[];done=set()
    if os.path.exists("stage1_partial.csv"):
        with open("stage1_partial.csv",newline="") as f:
            rd=csv.reader(f);next(rd)
            for r in rd: rows.append(r);done.add((r[2],int(r[3])))
    todo=[i for i,t in enumerate(T) if (t["name"],t["seed"]) not in done]
    print(len(T),"tasks,",len(done),"already done,",len(todo),"to run",flush=True)
    with mp.Pool(max(1,min(6,(os.cpu_count() or 2)-1)),initializer=init) as pool:
        for k,rr in enumerate(pool.imap_unordered(work,todo,chunksize=1)):
            rows+=rr;print("finished",k+1,"of",len(todo),flush=True)
            with open("stage1_partial.csv","w",newline="") as f:
                w=csv.writer(f);w.writerow(H);w.writerows(rows)
    with open("stage1_results.csv","w",newline="") as f:
        w=csv.writer(f);w.writerow(H);w.writerows(rows)
    print("ALL DONE. Send me stage1_results.csv")
