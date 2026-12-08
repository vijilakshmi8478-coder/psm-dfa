# run_struct.py - structured regular languages of growing size (binary alphabet), same learners as the scale study.
import csv,os,sys,time,random,multiprocessing as mp,fastlearn as F
from scale_probe import bacc
LANGS={
 "no run of 4 a":  (lambda s:"a"*4 not in s, 4),   "no run of 7 a": (lambda s:"a"*7 not in s, 7),
 "#a mod 5 = 0":   (lambda s:s.count("a")%5==0, 5),"#a mod 10 = 0":  (lambda s:s.count("a")%10==0, 10),
 "#a mod3,#b mod3":(lambda s:s.count("a")%3==0 and s.count("b")%3==0, 9),
 "#a mod4,#b mod4":(lambda s:s.count("a")%4==0 and s.count("b")%4==0, 16),
 "ends abab":      (lambda s:s.endswith("abab"), 5),  "ends ababab": (lambda s:s.endswith("ababab"), 7),
 "<=4 symbol changes":(lambda s:sum(x!=y for x,y in zip(s,s[1:]))<=4, 6),"<=8 symbol changes":(lambda s:sum(x!=y for x,y in zip(s,s[1:]))<=8, 10)}
SIZES=[250,500,1000]; SEEDS=range(1,21); CAP=30
LEARN=[("RPNI",lambda p,n:F.rpni(p,n),False),("EDSM",lambda p,n:F.edsm(p,n),True),
       ("PSM-BF",lambda p,n:F.psm_bf(p,n),False),("EDSM+PSM tie-break",lambda p,n:F.edsm(p,n,'h1'),True)]
def draw(rule,k,Lmax,rng,excl=()):
    out=set()
    while len(out)<k:
        L=rng.randint(1,Lmax); s="".join(rng.choice("ab") for _ in range(L))
        if s not in excl: out.add(s)
    return sorted(out)
def work(job):
    lang,N,seed=job; rule,ns=LANGS[lang]; rng=random.Random(hash_seed(lang,N,seed)); Lmax=max(12,2*ns+4)
    tr=draw(rule,N,Lmax,rng); te=draw(rule,3000,Lmax,rng,set(tr))
    pos=[s for s in tr if rule(s)]; neg=[s for s in tr if not rule(s)]
    tp=sum(rule(s) for s in te)/len(te)
    out=[]
    for nm,f,aug in LEARN:
        F.DEADLINE[0]=time.time()+CAP if nm in("PSM-BF","EDSM+PSM tie-break") else None
        t0=time.time()
        try:
            a,l=f(pos,neg)
            out.append([nm,lang,ns,N,seed,len(pos),len(neg),F.nstates(a,l,aug),round(bacc(lambda s:F.accepts(a,l,s),[(s,rule(s)) for s in te]),2),round(time.time()-t0,2),"ok"])
        except TimeoutError: out.append([nm,lang,ns,N,seed,len(pos),len(neg),"","",round(time.time()-t0,2),"TIMEOUT"])
    return out
import zlib
def hash_seed(lang,N,seed): return zlib.crc32(f"{lang}|{N}|{seed}".encode())
if __name__=="__main__":
    H=["Learner","Language","TargetStates","Train","Seed","NPos","NNeg","States","BalancedAcc","Seconds","Status"]
    jobs=[(l,N,s) for l in LANGS for N in SIZES for s in SEEDS]
    if "test" in sys.argv: jobs=[("no run of 4 a",250,1),("#a mod4,#b mod4",500,1)]
    rows=[];done=set();fn="struct_partial.csv"
    if os.path.exists(fn) and "test" not in sys.argv:
        with open(fn,newline="") as f:
            rd=csv.reader(f);next(rd)
            for r in rd: rows.append(r);done.add((r[1],int(r[3]),int(r[4])))
    todo=[j for j in jobs if j not in done]
    print(len(jobs),"jobs,",len(done)//4,"done,",len(todo),"to run",flush=True)
    with mp.Pool(max(1,min(6,(os.cpu_count() or 2)-1))) as pool:
        for k,rr in enumerate(pool.imap_unordered(work,todo,chunksize=1)):
            rows+=rr;print("finished",k+1,"of",len(todo),flush=True)
            if "test" not in sys.argv:
                with open(fn,"w",newline="") as f: w=csv.writer(f);w.writerow(H);w.writerows(rows)
    out="struct_test.csv" if "test" in sys.argv else "struct_results.csv"
    with open(out,"w",newline="") as f: w=csv.writer(f);w.writerow(H);w.writerows(rows)
    print("ALL DONE",out)
