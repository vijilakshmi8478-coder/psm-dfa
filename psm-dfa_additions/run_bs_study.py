# run_bs_study.py - adds BLUE* and RPNI*-style learners to the Paper 2 noise study (same 300 tasks, same noisy samples, same test sets).
# BLUE*-a05 / RPNI*-a05 : significance level alpha = 0.05 fixed.   BLUE*-hold / RPNI*-hold : alpha chosen by the same 70/30 hold-out as for rho.
import csv,os,sys,zlib,random,multiprocessing as mp,tasks,fastlearn as F,fastbs as B
from run_noise_study import noisy,bl,NOISE,NSEEDS
ALPHAS=[0.5,0.2,0.05,0.01]      # 0.5 = no error increase tolerated at all; 0.01 = most tolerant
FN={"BLUE*":B.blue_star,"RPNI*":B.rpni_star}
def select(f,pos,neg,seed):
    rng=random.Random(seed); P=pos[:];Q=neg[:]; rng.shuffle(P); rng.shuffle(Q)
    kp=max(1,int(.7*len(P))); kq=max(1,int(.7*len(Q))); best=None
    for a in ALPHAS:
        T,l=f(P[:kp],Q[:kq],a); v=bl(lambda s:F.accepts(T,l,s),P[kp:],Q[kq:])
        if best is None or v>best[0]+1e-9: best=(v,a)
    return best[1]
T0=None
def init():
    global T0
    old={(t["name"],t["seed"]) for t in tasks.gen_tasks(30)}
    T0=[t for t in tasks.gen_tasks(30+NSEEDS) if (t["name"],t["seed"]) not in old]
def work(i):
    t0=T0[i]; out=[]
    for p in NOISE:
        t=noisy(t0,p)
        for nm,f in FN.items():
            T,l=f(t["pos"],t["neg"],0.05)
            out.append([nm+"-a05",t0["name"],t0["seed"],p,F.nstates(T,l,True),round(tasks.bacc(lambda s:F.accepts(T,l,s),t["test"]),2),0.05])
            a=select(f,t["pos"],t["neg"],zlib.crc32(f'{t0["name"]}|{t0["seed"]}|{p}|{nm}'.encode()))
            T,l=f(t["pos"],t["neg"],a)
            out.append([nm+"-hold",t0["name"],t0["seed"],p,F.nstates(T,l,True),round(tasks.bacc(lambda s:F.accepts(T,l,s),t["test"]),2),a])
    return out
if __name__=="__main__":
    H=["Learner","Benchmark","Seed","NoisePct","States","BalancedAcc","Alpha"]
    init(); jobs=list(range(len(T0)))
    if "test" in sys.argv: jobs=jobs[:2]
    rows=[];done=set();fn="bs_partial.csv"
    if os.path.exists(fn) and "test" not in sys.argv:
        with open(fn,newline="") as f:
            rd=csv.reader(f);next(rd)
            for r in rd: rows.append(r);done.add((r[1],int(r[2])))
    todo=[i for i in jobs if (T0[i]["name"],T0[i]["seed"]) not in done]
    print(len(jobs),"tasks,",len(done),"already done,",len(todo),"to run",flush=True)
    with mp.Pool(max(1,min(6,(os.cpu_count() or 2)-1)),initializer=init) as pool:
        for k,rr in enumerate(pool.imap_unordered(work,todo,chunksize=1)):
            rows+=rr;print("finished",k+1,"of",len(todo),flush=True)
            if "test" not in sys.argv:
                with open(fn,"w",newline="") as f: w=csv.writer(f);w.writerow(H);w.writerows(rows)
    out="bs_test.csv" if "test" in sys.argv else "bs_results.csv"
    with open(out,"w",newline="") as f: w=csv.writer(f);w.writerow(H);w.writerows(rows)
    print("ALL DONE. Send me",out)
