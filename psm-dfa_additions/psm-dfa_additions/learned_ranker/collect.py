import sys,time,zlib,pickle,multiprocessing as mp,targets as G,learned as L,fastlearn as F
TRAIN=[("rand",8),("rand",16),("rand",24),("fam","norun4"),("fam","moda5"),("fam","modab3"),("fam","ends_abab"),("fam","chg4")]
SIZES=[250,500,1000]; NS=6
def task(kind,p,N,seed):
    if kind=="rand": dfa=G.random_target(p,zlib.crc32(f"t{p}|{seed}".encode())); Lmax=2*max(4,int(2*__import__("math").log2(p)))+3
    else: dfa=G.FAM[p](); Lmax=max(12,2*len(G.minimize(dfa)[0])+4)
    return dfa,G.make_task(dfa,N,zlib.crc32(f"{kind}{p}{N}{seed}".encode()),Lmax)
def work(job):
    kind,p,N,seed=job; dfa,t=task(kind,p,N,1000+seed)
    ct,ca,s0=G.minimize(dfa)
    def tgt_fn(T):
        tg=[-1]*len(T); tg[0]=s0; st=[0]
        while st:
            q=st.pop()
            for c in (0,1):
                ch=T[q][c]
                if ch>=0 and tg[ch]<0: tg[ch]=ct[tg[q]][c]; st.append(ch)
        return tg
    rows=[]; t0=time.time()
    Tt,lab=L.run(t["pos"],t["neg"],collect=rows,tgt_fn=tgt_fn)
    return job,rows,time.time()-t0
if __name__=="__main__":
    jobs=[(k,p,N,s) for k,p in TRAIN for N in SIZES for s in range(NS)]
    X=[];Y=[];Gp=[]
    with mp.Pool(2) as pool:
        for i,(job,rows,dt) in enumerate(pool.imap_unordered(work,jobs,chunksize=1)):
            for v,y in rows: X.append(v);Y.append(y);Gp.append(i)
            print(i+1,len(jobs),job,len(rows),round(dt,1),flush=True)
    pickle.dump((X,Y,Gp),open("train_data.pkl","wb")); print("rows",len(X),"positive share",sum(Y)/len(Y))
