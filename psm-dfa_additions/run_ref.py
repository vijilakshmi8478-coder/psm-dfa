# run_ref.py - reference-implementation check: our RPNI / EDSM against AALpy's RPNI / EDSM.
# Same clean-label tasks as the clean-label experiments (Tomita 1-7 and random DFAs 4/8/12 states, 10 seeds each, 60 training strings).
import csv,sys,time,traceback,warnings
warnings.filterwarnings('ignore')
import tasks,fastlearn as F
try:
    import aalpy; from aalpy.learning_algs import run_RPNI
    try: from aalpy.learning_algs import run_EDSM
    except Exception: run_EDSM=None
    AV=getattr(aalpy,"__version__","unknown")
except Exception as e:
    print("AALpy is not installed. Run:  pip install aalpy   and then run this script again."); print(e); sys.exit(1)
print("AALpy version:",AV,"| run_EDSM available:",run_EDSM is not None,flush=True)

def to_data(pos,neg): return [(list(s),True) for s in pos]+[(list(s),False) for s in neg]
def aal_accepts(m,s):
    m.reset_to_initial()
    for c in s:
        try:
            if m.step(c) is None: return False
        except (KeyError,AttributeError): return False   # missing transition: the string is rejected
    return bool(m.current_state.is_accepting)
def aal_rpni(pos,neg):
    return run_RPNI(to_data(pos,neg),automaton_type="dfa",algorithm="classic",print_info=False)
def aal_rpni_gsm(pos,neg):
    return run_RPNI(to_data(pos,neg),automaton_type="dfa",algorithm="gsm",print_info=False)
def aal_edsm(pos,neg):
    if run_EDSM is None: raise RuntimeError("run_EDSM not in this AALpy version")
    return run_EDSM(to_data(pos,neg),automaton_type="dfa",print_info=False)
def ours(f):
    def g(pos,neg):
        T,lab=f(pos,neg); return (lambda s:F.accepts(T,lab,s)),F.nstates(T,lab,True)
    return g
def theirs(f):
    def g(pos,neg):
        m=f(pos,neg); return (lambda s:aal_accepts(m,s)),len(m.states)
    return g
LEARN=[("Our RPNI",ours(lambda p,n:F.rpni(p,n,0))),("AALpy RPNI classic",theirs(aal_rpni)),("AALpy RPNI gsm",theirs(aal_rpni_gsm)),
       ("Our EDSM",ours(lambda p,n:F.edsm(p,n))),("AALpy EDSM",theirs(aal_edsm))]
PAIRS=[("Our RPNI","AALpy RPNI classic"),("Our RPNI","AALpy RPNI gsm"),("Our EDSM","AALpy EDSM")]
if __name__=="__main__":
    TS=tasks.gen_tasks(10)
    if "test" in sys.argv: TS=[TS[0],TS[len(TS)//2],TS[-1]]
    print(len(TS),"tasks",flush=True)
    rows=[];agr=[];errs={}
    for k,t in enumerate(TS):
        acc={}
        for nm,f in LEARN:
            t0=time.time()
            try:
                a,ns=f(t["pos"],t["neg"]); acc[nm]=a
                rows.append([nm,t["name"],t["seed"],ns,round(tasks.bacc(a,t["test"]),2),"ok",round(time.time()-t0,2)])
            except Exception as e:
                errs[nm]=repr(e); rows.append([nm,t["name"],t["seed"],"","", "ERROR "+repr(e)[:80],round(time.time()-t0,2)])
                if "test" in sys.argv: traceback.print_exc()
        for x,y in PAIRS:
            if x in acc and y in acc:
                same=sum(acc[x](s)==acc[y](s) for s,_ in t["test"]); agr.append([x,y,t["name"],t["seed"],round(100*same/len(t["test"]),2)])
        print("finished",k+1,"of",len(TS),flush=True)
    out="ref_test.csv" if "test" in sys.argv else "ref_results.csv"
    with open(out,"w",newline="") as f: w=csv.writer(f);w.writerow(["Learner","Benchmark","Seed","States","BalancedAcc","Status","Seconds"]);w.writerows(rows)
    with open(out.replace(".csv","_agree.csv"),"w",newline="") as f: w=csv.writer(f);w.writerow(["LearnerA","LearnerB","Benchmark","Seed","AgreePct"]);w.writerows(agr)
    print("AALpy version",AV)
    for nm,e in errs.items(): print("PROBLEM with",nm,":",e)
    print("ALL DONE. Send me",out,"and",out.replace(".csv","_agree.csv"),"(and the text of this window if there is a PROBLEM line).")
