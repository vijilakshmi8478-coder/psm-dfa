# run_noise2.py - pilot: tolerant merging. A merge is kept if the merged automaton accepts at most
# floor(rho*|S-|) of the (noisy) negative strings. Same budget for RPNI and PSM blue-fringe.
import csv, io, contextlib, multiprocessing as mp, tasks, run_noise as N
from run_experiments import run_family
from rpni_merging import RPNIMerger
from psm_variants import PSMBlueFringe
def tol(base,rho):
    class C(base):
        def is_consistent(self, neg):
            b=int(rho*len(neg)); c=0
            for s in neg:
                if self.accepts(s):
                    c+=1
                    if c>b: return False
            return True
    return C
def go(cls,t):
    with contextlib.redirect_stdout(io.StringIO()):
        n,m,acc=run_family(cls,t["pos"],t["neg"])
    return n,tasks.bacc(acc,t["test"])
T=None
def init():
    global T; T=tasks.gen_tasks(10); N.T=T
def work(i):
    t0=T[i]; out=[]
    for p in (0,5,10,20):
        t=N.noisy(t0,p)
        for rname,rho in (("oracle",p/100),("fixed10",0.10)):
            if rname=="fixed10" and p==10: continue
            for cn,base in (("RPNI-tol",RPNIMerger),("PSM-BF-tol",PSMBlueFringe)):
                n,b=go(tol(base,rho),t); out.append(["noise2",f"{cn} {rname}",t0["name"],t0["seed"],p,n,round(b,3)])
    return out
if __name__=="__main__":
    init(); rows=[]
    with mp.Pool(2,initializer=init) as pool:
        for k,rr in enumerate(pool.imap(work,range(len(T)),chunksize=1)): rows+=rr
    with open("noise2_results.csv","w",newline="") as f:
        w=csv.writer(f); w.writerow(["Group","Config","Benchmark","Seed","NoisePct","Final States","Acc"]); w.writerows(rows)
    print("ok",len(rows))
