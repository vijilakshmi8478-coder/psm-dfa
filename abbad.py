import gzip, random, sys, time, io, contextlib
import tasks, exp_core, hybrid
def load(path):
    L=gzip.open(path,'rt').read().split('\n')
    out=[]
    for l in L[1:]:
        p=l.split()
        if len(p)>=2: out.append(("".join(p[2:]) if False else "".join(chr(97+int(x)) for x in p[2:]), p[0]=='1'))
    return out
if __name__=="__main__":
    data=load(sys.argv[1]); n=int(sys.argv[2]); seed=int(sys.argv[3])
    rng=random.Random(seed); rng.shuffle(data)
    tr=data[:n]; te=data[n:]
    t=dict(pos=[s for s,y in tr if y],neg=[s for s,y in tr if not y],test=te)
    print(len(t['pos']),len(t['neg']),len(te),flush=True)
    for name,f in [("RPNI",lambda:exp_core.run_rpni(t)),("EDSM",lambda:exp_core.run_hyb(t,"edsm")),("BF",lambda:exp_core.run_psm_bf(t))]:
        t0=time.time(); r=f(); print(name,r,round(time.time()-t0,1),flush=True)
