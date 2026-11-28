# run_extra.py - PSM red/blue and global PSM-DFA on the same 300 tasks (30 samples per benchmark)
import csv, io, contextlib, multiprocessing as mp, tasks
from run_experiments import run_family
from psm_variants import PSMRedBlue
from recursive_merging import RecursiveMerger
T=None
def init():
    global T; T=tasks.gen_tasks(30)
def work(i):
    t=T[i]; out=[]
    for name,cls in [("PSM red/blue",PSMRedBlue)]:
        with contextlib.redirect_stdout(io.StringIO()):
            n,m,acc=run_family(cls,t["pos"],t["neg"])
        out.append(["baseline",name,t["name"],t["seed"],n,round(tasks.bacc(acc,t["test"]),3)])
    return out
if __name__=="__main__":
    init()
    with mp.Pool(2,initializer=init) as p: rows=[r for rr in p.imap(work,range(len(T)),chunksize=2) for r in rr]
    with open("extra_results.csv","w",newline="") as f:
        w=csv.writer(f); w.writerow(["Group","Config","Benchmark","Seed","Final States","Held-out Balanced Acc (%)"]); w.writerows(rows)
    print("ok",len(rows))
