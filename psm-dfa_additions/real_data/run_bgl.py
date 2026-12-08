# run_real.py - Paper 2, real-data study: BGL (Loghub) windows of 20 log lines, 52 event symbols, normal (positive) vs anomalous (negative) blocks.
# Training: npc strings per class (npc = 15,30,50,75,100,150), 20 seeds; training labels flipped with prob 0/10/20 %; test = all other strings, labels clean.
# Learners: RPNI-tol, EDSM-tol, PSM-BF-tol (rho by 70/30 hold-out from {0,.05,.10,.20}); PSM-BF runs over 60 s -> TIMEOUT.
import csv,os,sys,time,zlib,random,multiprocessing as mp
import fastlearn as F,fasttol as FT
NPC=[15,30,50,75,100,150]; NOISE=[0,10,20]; NSEEDS=20; CAP=60; RHOS=[0,0.05,0.10,0.20]
def load():
    pos,neg=[],[]
    for l in open("bgl_sample.txt"):
        s,y=l.rstrip("\n").split("\t"); (pos if y=="TRUE" else neg).append(s)
    return pos,neg
LEARN={"RPNI-tol":(lambda p,n,r:F.rpni(p,n,r),False),"EDSM-tol":(lambda p,n,r:FT.edsm_tol(p,n,r),False),"PSM-BF-tol":(lambda p,n,r:F.psm_bf(p,n,r),True)}
def run(f,pos,neg,par,limit):
    F.DEADLINE[0]=time.time()+CAP if limit else None
    try: return f(pos,neg,par)
    except TimeoutError: return None
    finally: F.DEADLINE[0]=None
def bl(acc,pos,neg):
    tp=sum(acc(s) for s in pos)/max(len(pos),1); tn=sum(not acc(s) for s in neg)/max(len(neg),1); return 50*(tp+tn)
def select(nm,pos,neg,seed):
    f,limit=LEARN[nm]; rng=random.Random(seed); P=pos[:];Q=neg[:]; rng.shuffle(P); rng.shuffle(Q)
    kp=max(1,int(.7*len(P))); kq=max(1,int(.7*len(Q))); best=None
    for g in RHOS:
        r=run(f,P[:kp],Q[:kq],g,limit)
        v=-1 if r is None else bl(lambda s:F.accepts(r[0],r[1],s),P[kp:],Q[kq:])
        if best is None or v>best[0]+1e-9: best=(v,g)
    return best[1]
DATA=None
def init():
    global DATA
    DATA=load(); F.setalpha("".join(sorted(set(c for s in DATA[0]+DATA[1] for c in s))))
def work(j):
    npc,seed=j; pos,neg=DATA; rng=random.Random(npc*1000+seed)
    P=rng.sample(pos,npc); N=rng.sample(neg,npc); tp=set(P); tn=set(N)
    tpos=[s for s in pos if s not in tp]; tneg=[s for s in neg if s not in tn]; out=[]
    for p in NOISE:
        r2=random.Random(f"{npc}|{seed}|{p}"); tr=[(s,True) for s in P]+[(s,False) for s in N]; Pp=[];Nn=[]
        for s,y in tr:
            if r2.random()<p/100: y=not y
            (Pp if y else Nn).append(s)
        for nm,(f,limit) in LEARN.items():
            t1=time.time(); g=select(nm,Pp,Nn,zlib.crc32(f"{npc}|{seed}|{p}|{nm}".encode()))
            r=run(f,Pp,Nn,g,limit); sec=round(time.time()-t1,1)
            if r is None: out.append([nm,npc,seed,p,"","",g,"TIMEOUT",sec])
            else: out.append([nm,npc,seed,p,F.nstates(r[0],r[1],not limit),round(bl(lambda s:F.accepts(r[0],r[1],s),tpos,tneg),2),g,"ok",sec])
    return out
if __name__=="__main__":
    Hd=["Learner","PerClass","Seed","NoisePct","States","BalancedAcc","Rho","Status","Seconds"]
    J=[(n,s) for n in NPC for s in range(NSEEDS)]
    if "test" in sys.argv: J=[(15,0),(50,0),(150,0)]
    if "pilot" in sys.argv: J=[(30,0),(150,0)]
    rows=[];done=set();fn="bgl_partial.csv"
    if os.path.exists(fn) and "test" not in sys.argv and "pilot" not in sys.argv:
        with open(fn,newline="") as f:
            rd=csv.reader(f);next(rd)
            for r in rd: rows.append(r);done.add((int(r[1]),int(r[2])))
    todo=[j for j in J if j not in done]
    print(len(J),"tasks,",len(done),"already done,",len(todo),"to run",flush=True)
    with mp.Pool(max(1,min(6,(os.cpu_count() or 2)-1)),initializer=init) as pool:
        for k,rr in enumerate(pool.imap_unordered(work,todo,chunksize=1)):
            rows+=rr;print("finished",k+1,"of",len(todo),flush=True)
            if "test" not in sys.argv and "pilot" not in sys.argv:
                with open(fn,"w",newline="") as f: w=csv.writer(f);w.writerow(Hd);w.writerows(rows)
    out="bgl_test.csv" if ("test" in sys.argv or "pilot" in sys.argv) else "bgl_results.csv"
    with open(out,"w",newline="") as f: w=csv.writer(f);w.writerow(Hd);w.writerows(rows)
    print("ALL DONE. Send me",out)
