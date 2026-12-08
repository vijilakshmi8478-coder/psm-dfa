import io,contextlib,tasks,fastlearn as F,exp_core as X,psm_variants,run_experiments as RE
from pta import PTA
from psm_variants import PSMBlueFringe
from rpni_merging import RPNIMerger
from cleanup import DFACleanup
import edsm_bluefringe as E, hybrid
T=tasks.gen_tasks(10)
def old_family(cls,t):
    pta=PTA();pta.build_pta(t["pos"]);m=cls(pta)
    with contextlib.redirect_stdout(io.StringIO()): pta=m.run(t["neg"])
    DFACleanup().remove_unreachable_states(pta)
    def acc(s):
        q=pta.initial_state
        for ch in s:
            if ch not in q.transitions: return False
            q=q.transitions[ch]
        return q.is_accepting
    return acc,len(pta.states),m.accepted_merges
res={}
for nm in("PSM-BF","RPNI","EDSM"): res[nm]=dict(n=0,same_pred=0,same_states=0,same_merges=0)
for t in T:
    strs=[s for s,_ in t["test"]]+t["pos"]+t["neg"]
    # PSM-BF
    a,ns,mm=old_family(PSMBlueFringe,t); Tf,lf=F.psm_bf(t["pos"],t["neg"])
    r=res["PSM-BF"];r["n"]+=1
    r["same_pred"]+= all(a(s)==F.accepts(Tf,lf,s) for s in strs); r["same_states"]+= ns==F.nstates(Tf,lf)
    # RPNI
    a,ns,mm=old_family(RPNIMerger,t); Tf,lf=F.rpni(t["pos"],t["neg"])
    r=res["RPNI"];r["n"]+=1
    r["same_pred"]+= all(a(s)==F.accepts(Tf,lf,s) for s in strs); r["same_states"]+= ns==F.nstates(Tf,lf)
    # EDSM
    au=hybrid.learn(t["pos"],t["neg"],"edsm"); Tf,lf=F.edsm(t["pos"],t["neg"])
    r=res["EDSM"];r["n"]+=1
    r["same_pred"]+= all(E.accepts(au,s)==F.accepts(Tf,lf,s) for s in strs); r["same_states"]+= len(au)==F.nstates(Tf,lf,True)
print(res)
