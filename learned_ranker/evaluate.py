import os
os.environ['OMP_NUM_THREADS']='1'
import pickle,sys,time,zlib,csv,math,numpy as np,multiprocessing as mp
import targets as G,learned as L,fastlearn as F
from scale_probe import bacc
TEST=[("rand",16,[250,500,1000]),("rand",32,[500,1000,2000]),("fam","norun7",[250,500,1000]),("fam","moda10",[250,500,1000]),
      ("fam","modab4",[250,500,1000]),("fam","ends_ababab",[250,500,1000]),("fam","chg8",[250,500,1000])]
SEEDS=range(1,21); M=None
def init():
    global M; M=pickle.load(open("model.pkl","rb"))
def work(job):
    kind,p,N,seed=job
    if kind=="rand": dfa=G.random_target(p,zlib.crc32(f"test{p}|{seed}".encode())); Lmax=2*max(4,int(2*math.log2(p)))+3
    else: dfa=G.FAM[p](); Lmax=max(12,2*len(G.minimize(dfa)[0])+4)
    t=G.make_task(dfa,N,zlib.crc32(f"T{kind}{p}{N}{seed}".encode()),Lmax); out=[]
    for nm,fn in (("EDSM",lambda:F.edsm(t["pos"],t["neg"])),("LEARNED",lambda:L.run(t["pos"],t["neg"],model=lambda X:M.predict_proba(X)[:,1]))):
        t0=time.time(); a,l=fn()
        out.append([nm,kind,p,N,seed,F.nstates(a,l,True),round(bacc(lambda s:F.accepts(a,l,s),t["test"]),2),round(time.time()-t0,1)])
    return out
if __name__=="__main__":
    jobs=[(k,p,N,s) for k,p,Ns in TEST for N in Ns for s in SEEDS]; rows=[]
    with mp.Pool(2,initializer=init) as pool:
        for i,rr in enumerate(pool.imap_unordered(work,jobs,chunksize=1)):
            rows+=rr; print(i+1,len(jobs),flush=True)
            with open("eval_partial.csv","w",newline="") as f: w=csv.writer(f);w.writerow(["Learner","Kind","Target","Train","Seed","States","Acc","Sec"]);w.writerows(rows)
    print("ALL DONE")
