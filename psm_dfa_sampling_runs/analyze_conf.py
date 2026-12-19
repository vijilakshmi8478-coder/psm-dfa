# analyze_conf.py - fits the coverage threshold on the OLD seeds (100-119, protocol_results.csv), then evaluates on the FRESH seeds (300-319, conf_results.csv).
import csv, sys, random, zlib, collections, statistics as st, json, os
from scipy import stats
import agree_pilot as A, protocol_study as P
from coverage_lib import prefix_coverage
def load(fn):
    d = collections.defaultdict(dict)
    for r in csv.DictReader(open(fn)):
        if r['TimedOut'] == '0': d[(r['Benchmark'], int(r['Seed']), r['Protocol'], int(r['N']), int(r['NoisePct']))][r['Learner']] = float(r['BalancedAcc'])
    return {k: v for k, v in d.items() if 'edsm_h' in v and 'psm_h' in v}
def old_cov():
    fn = 'old_cov.json'
    if os.path.exists(fn): return {tuple(k.split('|')): v for k, v in json.load(open(fn)).items()}
    out = {}
    for si, spec in enumerate(A.SPECS):
        for seed in P.SEEDS:
            rule = A.get_rule(spec, seed)
            for proto in P.PROTOS:
                for N in P.SIZES:
                    rng = random.Random(zlib.crc32(f"{spec[0]}|{seed}|{proto}|{N}".encode())); smp = P.draw(rule, spec[2], proto, N, rng)
                    out[(spec[0], str(seed), proto, str(N))] = prefix_coverage({s for s, _ in smp}, f"{spec[0]}|{seed}|{proto}|{N}")
    json.dump({'|'.join(k): v for k, v in out.items()}, open(fn, 'w')); return out
def fit_tau(d, cov):
    best = None
    for tau in [x / 100 for x in range(50, 100)]:
        m = st.mean((v['psm_h'] if cov[(k[0], str(k[1]), k[2], str(k[3]))] < tau else v['edsm_h']) for k, v in d.items())
        if best is None or m > best[0]: best = (m, tau)
    return best[1]
if __name__ == '__main__':
    old = load('protocol_results.csv'); oc = old_cov(); tau = fit_tau(old, oc)
    print('threshold fitted on old seeds 100-119: tau =', tau, '(PSM if coverage < tau, else EDSM)')
    if 'fit' in sys.argv: sys.exit()
    new = load('conf_results.csv'); nc = {}
    for r in csv.DictReader(open('conf_results.csv')): nc[(r['Benchmark'], r['Seed'], r['Protocol'], r['N'])] = float(r['Coverage'])
    print(len(new), 'fresh units from', len({(k[0], k[1]) for k in new}), 'tasks')
    cells = collections.defaultdict(list)
    for k, v in new.items(): cells[(k[2], k[3], k[4])].append((nc[(k[0], str(k[1]), k[2], str(k[3]))], v['psm_h'] - v['edsm_h']))
    cm = [(st.mean(x[0] for x in L), st.mean(x[1] for x in L)) for L in cells.values()]
    rho, p = stats.spearmanr([c for c, g in cm], [g for c, g in cm])
    print(f'(i) cell-level Spearman(coverage, PSM-EDSM gap) over {len(cm)} cells: {rho:+.3f}, p={p:.4f}  (need <= -0.6 and p<.05)')
    pt = collections.defaultdict(lambda: [[], [], []])
    for k, v in new.items():
        c = nc[(k[0], str(k[1]), k[2], str(k[3]))]; sel = v['psm_h'] if c < tau else v['edsm_h']; t = pt[(k[0], k[1])]
        t[0].append(sel); t[1].append(v['edsm_h']); t[2].append(v['psm_h'])
    S = [st.mean(t[0]) for t in pt.values()]; E = [st.mean(t[1]) for t in pt.values()]; Pm = [st.mean(t[2]) for t in pt.values()]
    dE = [a - b for a, b in zip(S, E)]; dP = [a - b for a, b in zip(S, Pm)]
    pE = stats.wilcoxon(dE).pvalue; pP = stats.wilcoxon(dP).pvalue
    print(f'(ii) selector minus always-EDSM {st.mean(dE):+.2f} (p={pE:.4f}); minus always-PSM {st.mean(dP):+.2f} (p={pP:.4f}); {len(S)} tasks (need >= +2.0 each, p<.05)')
    ok = rho <= -0.6 and p < .05 and st.mean(dE) >= 2.0 and pE < .05 and st.mean(dP) >= 2.0 and pP < .05
    print('GATE', 'PASS' if ok else 'FAIL')
