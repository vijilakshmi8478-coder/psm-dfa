import csv, multiprocessing as mp, tasks, exp_core as X
KS=[1,2,5,10,20,50]
T=None
def init():
    global T; T=tasks.gen_tasks(30)
def work(i):
    t=T[i]; return [["H3 K=%g"%K,t["name"],t["seed"]]+[round(v,3) if isinstance(v,float) else v for v in X.run_hyb(t,"h3",K)] for K in KS]
if __name__=="__main__":
    init()
    with mp.Pool(2,initializer=init) as p: rows=[r for rr in p.imap(work,range(len(T)),chunksize=2) for r in rr]
    with open("k_results.csv","w",newline="") as f:
        w=csv.writer(f); w.writerow(["Config","Benchmark","Seed","Final States","Held-out Balanced Acc (%)"]); w.writerows(rows)
    print("ok",len(rows))
