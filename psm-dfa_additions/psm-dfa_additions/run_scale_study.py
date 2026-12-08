# run_scale_study.py - scale study on Abbadingo-style random target DFAs (binary alphabet).
# Learners: RPNI, EDSM, PSM-BF (positives-only PTA + negative check), EDSM+PSM tie-break (h1), PSM on augmented PTA (psm).
# PSM-based learners have a time cap (CAP seconds); a capped run is recorded as TIMEOUT.
import csv,os,sys,time,multiprocessing as mp,fastlearn as F
from scale_probe import make,bacc
TARGETS=[16,32,64]; SIZES=[250,500,1000,2000,4000]; SEEDS=range(1,21); CAP=60
LEARN=[("RPNI",lambda p,n:F.rpni(p,n),False),("EDSM",lambda p,n:F.edsm(p,n),True),
       ("PSM-BF",lambda p,n:F.psm_bf(p,n),False),("EDSM+PSM tie-break",lambda p,n:F.edsm(p,n,'h1'),True),("PSM augmented",lambda p,n:F.edsm(p,n,'psm'),True)]
def work(job):
    n,N,seed=job; t=make(n,N,seed*1000+n); out=[]
    for nm,f,aug in LEARN:
        F.DEADLINE[0]=time.time()+CAP if nm in("PSM-BF","EDSM+PSM tie-break","PSM augmented") else None
        t0=time.time()
        try:
            a,l=f(t["pos"],t["neg"]); dt=time.time()-t0
            out.append([nm,n,N,seed,F.nstates(a,l,aug),round(bacc(lambda s:F.accepts(a,l,s),t["test"]),2),round(dt,2),"ok"])
        except TimeoutError:
            out.append([nm,n,N,seed,"","",round(time.time()-t0,2),"TIMEOUT"])
    return out
if __name__=="__main__":
    H=["Learner","TargetStates","Train","Seed","States","BalancedAcc","Seconds","Status"]
    jobs=[(n,N,s) for n in TARGETS for N in SIZES for s in SEEDS]
    if len(sys.argv)>1 and sys.argv[1]=="test": jobs=[(32,500,1),(32,500,2)]
    rows=[];done=set()
    fn="scale_partial.csv"
    if os.path.exists(fn) and "test" not in sys.argv:
        with open(fn,newline="") as f:
            rd=csv.reader(f);next(rd)
            for r in rd: rows.append(r);done.add((int(r[1]),int(r[2]),int(r[3])))
    todo=[j for j in jobs if j not in done]
    print(len(jobs),"jobs,",len(done)//5,"done,",len(todo),"to run",flush=True)
    with mp.Pool(max(1,min(6,(os.cpu_count() or 2)-1))) as pool:
        for k,rr in enumerate(pool.imap_unordered(work,todo,chunksize=1)):
            rows+=rr;print("finished",k+1,"of",len(todo),flush=True)
            if "test" not in sys.argv:
                with open(fn,"w",newline="") as f: w=csv.writer(f);w.writerow(H);w.writerows(rows)
    out="scale_test.csv" if "test" in sys.argv else "scale_results.csv"
    with open(out,"w",newline="") as f: w=csv.writer(f);w.writerow(H);w.writerows(rows)
    print("ALL DONE. Send me",out)
