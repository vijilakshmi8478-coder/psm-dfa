# run_abb.py - Paper 2: Abbadingo-style study. Random binary DFAs (~16/32/48 states), noise-free, training size N = c*n strings with c in {12,20,28}
# (sparse to moderately sparse), 20 seeds per cell. Learners: RPNI, EDSM, PSM-BF (60 s cap -> TIMEOUT), Hybrid (tau=4 fixed in advance). Test: 1000 unseen strings, balanced accuracy.
import csv,os,sys,time,multiprocessing as mp
import absgen,fastlearn as F,fasthyb as H
SIZES=[16,32,48]; CS=[12,20,28]; NSEEDS=20; CAP=60
LEARN=[("RPNI",lambda p,n:F.rpni(p,n)),("EDSM",lambda p,n:F.edsm(p,n)),("PSM-BF",lambda p,n:F.psm_bf(p,n)),("Hybrid-tau4",lambda p,n:H.edsm_hyb(p,n,0,4))]
def bacc(r,test):
    T,l=r;tp=tn=P=Q=0
    for s,y in test:
        a=F.accepts(T,l,s)
        if y: P+=1;tp+=a
        else: Q+=1;tn+=not a
    return round(50*(tp/max(P,1)+tn/max(Q,1)),2)
def jobs(): return [(n,c,s) for n in SIZES for c in CS for s in range(NSEEDS)]
def work(j):
    n,c,s=j; t=absgen.make(n,c*n,5000+s*100+n); out=[]
    for nm,f in LEARN:
        F.DEADLINE[0]=time.time()+CAP; t0=time.time()
        try:
            r=f(t["pos"],t["neg"]); out.append([nm,n,c,s,t["n"],len(t["pos"]),len(t["neg"]),F.nstates(r[0],r[1],nm!="RPNI" and nm!="PSM-BF"),bacc(r,t["test"]),"ok",round(time.time()-t0,1)])
        except TimeoutError: out.append([nm,n,c,s,t["n"],len(t["pos"]),len(t["neg"]),"","","TIMEOUT",round(time.time()-t0,1)])
        finally: F.DEADLINE[0]=None
    return out
if __name__=="__main__":
    Hd=["Learner","N_states_nominal","c","Seed","TargetStates","Pos","Neg","States","BalancedAcc","Status","Seconds"]
    J=jobs()
    if "test" in sys.argv: J=[(16,12,0),(32,20,0),(48,28,0)]
    rows=[];done=set();fn="abb_partial.csv"
    if os.path.exists(fn) and "test" not in sys.argv:
        with open(fn,newline="") as f:
            rd=csv.reader(f);next(rd)
            for r in rd: rows.append(r);done.add((int(r[1]),int(r[2]),int(r[3])))
    todo=[j for j in J if j not in done]
    print(len(J),"tasks,",len(done),"already done,",len(todo),"to run",flush=True)
    with mp.Pool(max(1,min(6,(os.cpu_count() or 2)-1))) as pool:
        for k,rr in enumerate(pool.imap_unordered(work,todo,chunksize=1)):
            rows+=rr;print("finished",k+1,"of",len(todo),flush=True)
            if "test" not in sys.argv:
                with open(fn,"w",newline="") as f: w=csv.writer(f);w.writerow(Hd);w.writerows(rows)
    out="abb_test.csv" if "test" in sys.argv else "abb_results.csv"
    with open(out,"w",newline="") as f: w=csv.writer(f);w.writerow(Hd);w.writerows(rows)
    print("ALL DONE. Send me",out)
