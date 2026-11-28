# run_hdfs.py - HDFS (Loghub) sequences: 30 random training samples (30 normal + 30 anomaly), balanced held-out test
import csv, io, sys, time, random, contextlib, multiprocessing as mp
import tasks, exp_core as X
from run_experiments import run_family
from psm_variants import PSMRedBlue
D=None
def load(path="hdfs_sample.txt"):
    pos,neg=[],[]
    for l in open(path):
        s,y=l.rstrip("\n").split("\t"); (pos if y=="TRUE" else neg).append(s)
    return pos,neg
def make(seed,npc=30):
    pos,neg=load(); rng=random.Random(seed)
    P=rng.sample(pos,npc); N=rng.sample(neg,npc)
    tp=set(P); tn=set(N)
    test=[(s,True) for s in pos if s not in tp]+[(s,False) for s in neg if s not in tn]
    return dict(name="HDFS",seed=seed,pos=sorted(P),neg=sorted(N),test=test)
NPC=30
def setn(n):
    global NPC; NPC=n
def work(seed):
    t=make(seed,NPC); out=[]
    def add(name,n,b,sec): out.append([f"hdfs{NPC}",name,t["name"],seed,n,round(b,3),round(sec,2)])
    t0=time.time(); n,b=X.run_rpni(t); add("RPNI",n,b,time.time()-t0)
    t0=time.time(); n,b=X.run_hyb(t,"edsm"); add("EDSM",n,b,time.time()-t0)
    t0=time.time(); n,b=X.run_hyb(t,"h1"); add("EDSM+PSM tie-break (H1)",n,b,time.time()-t0)
    t0=time.time(); n,b=X.run_psm_bf(t,w=(0.35,0.25,0.15,0.10,0.15),gamma=0.85,dmax=4,lam=0.70); add("PSM blue-fringe",n,b,time.time()-t0)
    t0=time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        n,m,acc=run_family(PSMRedBlue,t["pos"],t["neg"])
    add("PSM red/blue",n,tasks.bacc(acc,t["test"]),time.time()-t0)
    return out
if __name__=="__main__":
    NPC=int(sys.argv[1]); OUT=sys.argv[2]; seeds=list(range(1,31))
    mp.set_start_method("fork")
    with mp.Pool(2,initializer=setn,initargs=(NPC,)) as p: rows=[r for rr in p.imap(work,seeds) for r in rr]
    with open(OUT,"w",newline="") as f:
        w=csv.writer(f); w.writerow(["Group","Config","Benchmark","Seed","Final States","Held-out Balanced Acc (%)","Time (s)"]); w.writerows(rows)
    print('ok',len(rows))
