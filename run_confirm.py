# run_confirm.py - confirmation set: seeds 31-40 per benchmark, never used before
import csv, io, contextlib, multiprocessing as mp, tasks, exp_core as X
from run_experiments import run_family
from psm_variants import PSMRedBlue
T=None
def init():
    global T
    old={(t["name"],t["seed"]) for t in tasks.gen_tasks(30)}
    T=[t for t in tasks.gen_tasks(40) if (t["name"],t["seed"]) not in old]
def work(i):
    t=T[i]; out=[]
    def add(name,n,b): out.append(["confirm",name,t["name"],t["seed"],n,round(b,3)])
    n,b=X.run_rpni(t); add("RPNI",n,b)
    n,b=X.run_hyb(t,"edsm"); add("EDSM",n,b)
    n,b=X.run_hyb(t,"h1"); add("EDSM+PSM tie-break (H1)",n,b)
    n,b=X.run_psm_bf(t,w=(0.35,0.25,0.15,0.10,0.15),gamma=0.85,dmax=4,lam=0.70); add("PSM blue-fringe",n,b)
    with contextlib.redirect_stdout(io.StringIO()):
        n,m,acc=run_family(PSMRedBlue,t["pos"],t["neg"])
    add("PSM red/blue",n,tasks.bacc(acc,t["test"]))
    return out
if __name__=="__main__":
    init(); print(len(T),"tasks",flush=True)
    with mp.Pool(2,initializer=init) as p: rows=[r for rr in p.imap(work,range(len(T)),chunksize=1) for r in rr]
    with open("confirm_results.csv","w",newline="") as f:
        w=csv.writer(f); w.writerow(["Group","Config","Benchmark","Seed","Final States","Held-out Balanced Acc (%)"]); w.writerows(rows)
    print("ok",len(rows))
