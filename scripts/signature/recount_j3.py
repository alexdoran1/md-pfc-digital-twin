# J3 recount of READ_IMPORTANCE_20261118, hub worker 19 Nov 2026. Own code (numpy/json only); does not import chat1_clustersig_export_20261113.py.
# Input: one row per state reduced from the 200 ms window feature archives (mean over all 256 trials x 37 windows), the break-cluster target json, the prereg pools.
import numpy as np, json, sys

if len(sys.argv)>1 and sys.argv[1]=='--stress-fixed':
    import hashlib
    from pathlib import Path
    model_path,noise_path,clean_path,dest=sys.argv[2:6]
    D=json.load(open(model_path));N=np.load(noise_path);C=np.load(clean_path)
    cand=D['candidates'];states=D['states']
    def rows(R):
        names=[str(k) for k in R['names']];ix={(str(n),str(a)):j for j,(n,a) in enumerate(zip(R['net'],R['arm']))}
        index=[ix[(n,a)] for n,a,_ in states];means=R['mean'][index];cv=R['wm_std'][index]/(abs(R['wm_mean'][index])+1e-30)
        x=np.nan_to_num(np.c_[means,cv,means[:,names.index('P_share_gamma')]+means[:,names.index('P_share_hgamma')]])
        assert len(cand)==x.shape[1];return x
    X=rows(C);Q=rows(N);out={}
    for label in ['MD gain loss','PV loss','recurrent E loss']:
        folds={k:v for k,v in D['models'].items() if k.startswith(label+'|all91|')};clean={};noisy={};truth={};network={}
        for key,m in folds.items():
            ids=np.asarray(m['class_mask'])[m['test_indices']];cols=m['cols'];w=np.asarray(m['weight']);b=np.asarray(m['intercept']);mu=np.asarray(m['mean']);sd=np.asarray(m['sd'])
            pc=(((X[ids]-mu)/sd)[:,cols]@w+b).argmax(1);pn=(((Q[ids]-mu)/sd)[:,cols]@w+b).argmax(1)
            assert pc.tolist()==m['predictions'],('clean model reproduction',key)
            for i,y,c,n in zip(ids,m['labels'],pc,pn):
                assert int(i) not in truth;truth[int(i)]=y;clean[int(i)]=int(c);noisy[int(i)]=int(n);network[int(i)]=states[i][0]
        order=sorted(truth);y=np.array([truth[i] for i in order]);pc=np.array([clean[i] for i in order]);pn=np.array([noisy[i] for i in order]);g=np.array([network[i] for i in order]);nets=np.unique(g)
        bal=lambda p,yy:float(np.mean([(p[yy==k]==k).mean() for k in (0,1)]))
        boot=[];rng=np.random.RandomState(20261118)
        for _ in range(2000):
            sample=rng.choice(nets,len(nets),replace=True);ix=np.concatenate([np.flatnonzero(g==n) for n in sample])
            if len(np.unique(y[ix]))==2:boot.append([bal(pc[ix],y[ix]),bal(pn[ix],y[ix]),bal(pn[ix],y[ix])-bal(pc[ix],y[ix])])
        boot=np.array(boot);out[label]=dict(n_states=len(y),n_fault_states=int((y==0).sum()),n_healthy_states=int((y==1).sum()),n_networks=len(nets),clean_balanced_accuracy=bal(pc,y),noise_balanced_accuracy=bal(pn,y),intervals=np.percentile(boot,[2.5,97.5],axis=0).T.tolist(),noise_sensitivity=float((pn[y==0]==0).mean()),noise_specificity=float((pn[y==1]==1).mean()),state_indices=order,labels=y.tolist(),clean_predictions=pc.tolist(),noise_predictions=pn.tolist(),networks=g.tolist())
    result=dict(task='fixed clean-fit break-cluster vs healthy; not imposed-fault diagnosis',results=out,inputs={str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (model_path,noise_path,clean_path)},scorer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    Path(dest).write_text(json.dumps(result,indent=1));print(json.dumps({k:{z:v for z,v in a.items() if z in ('clean_balanced_accuracy','noise_balanced_accuracy','intervals','noise_sensitivity','noise_specificity')} for k,a in out.items()},indent=1));raise SystemExit(0)

ROWS, TJ, PRE, OUT = sys.argv[1:5]
ONLY = "--models-only" in sys.argv[5:]
MODELS = {}
R = np.load(ROWS); names = [str(x) for x in R['names']]; rnet = [str(x) for x in R['net']]; rarm = [str(x) for x in R['arm']]
key = {(a, b): i for i, (a, b) in enumerate(zip(rnet, rarm))}
TG = json.load(open(TJ))['target']; NETS = sorted(set(k.split('|')[0] for k in TG))
STATES = [(k.split('|')[0], k.split('|')[1] + '_untreated', int(v)) for k, v in sorted(TG.items())] + [(u, 'healthy', 3) for u in NETS]
ri = np.array([key[(s[0], s[1])] for s in STATES]); cls = np.array([s[2] for s in STATES]); net = np.array([s[0] for s in STATES])
assert (R['cls'][ri] == cls).all()
m = R['mean'][ri]; cv = R['wm_std'][ri] / (np.abs(R['wm_mean'][ri]) + 1e-30)
CAND = names + ['P_cv_rec', 'M_cv_rec', 'P_g100']
X = np.nan_to_num(np.c_[m, cv[:, 0], cv[:, 1], m[:, names.index('P_share_gamma')] + m[:, names.index('P_share_hgamma')]])
P = json.load(open(PRE))['pools']; MEAS = []
for pn in ('band_power_40', 'coupling_13', 'other_two_contact_9', 'fourway_top_extra'):
    for k in P[pn]:
        if k not in MEAS: MEAS.append(k)
POOLS = {'all91': P['all91'], 'measured': MEAS}
if ONLY: POOLS={'all91':P['all91']}; MEAS=[]


def ridge_int(Z, Y, lam):
    # ridge with an unpenalised intercept, by centring
    zb = Z.mean(0); yb = Y.mean(0); Zc = Z - zb; w = np.linalg.solve(Zc.T @ Zc + lam * np.eye(Z.shape[1]), Zc.T @ (Y - yb)); return w, yb - zb @ w


def lono(Z, Y, g, lam):
    pred = np.zeros_like(Y)
    for v in np.unique(g):
        te = g == v; w, b = ridge_int(Z[~te], Y[~te], lam); pred[te] = Z[te] @ w + b
    return float(((pred - Y) ** 2).sum()), pred


def balacc(p, y, k): return float(np.mean([(p[y == c] == c).mean() for c in range(k) if (y == c).any()]))


def fit_predict(Zt, Yt, yt, gt, cols, Zte, k):
    best = None
    for lam in (1.0, 10.0, 100.0):
        e, pr = lono(Zt[:, cols], Yt, gt, lam); sc = (balacc(pr.argmax(1), yt, k), -e)
        if best is None or sc > best[0]: best = (sc, lam)
    global LAST_MODEL
    w, b = ridge_int(Zt[:, cols], Yt, best[1]); LAST_MODEL=dict(lambda_=best[1],cols=list(cols),weight=w.tolist(),intercept=b.tolist()); return (Zte[:, cols] @ w + b).argmax(1)


def forward4(Zt, Yt, yt, gt, allow):
    gm = Zt.mean(0); cl = np.unique(yt)
    ssb = sum((yt == c).sum() * (Zt[yt == c].mean(0) - gm) ** 2 for c in cl); ssw = sum(((Zt[yt == c] - Zt[yt == c].mean(0)) ** 2).sum(0) for c in cl)
    cand = [int(c) for c in np.argsort(-(ssb / (ssw + 1e-12))) if int(c) in allow][:30]; sel = []
    for _ in range(4):
        best = None
        for c in cand:
            if c in sel: continue
            e, _p = lono(Zt[:, sel + [c]], Yt, gt, 10.0)
            if best is None or e < best[0]: best = (e, c)
        sel.append(best[1])
    return sel


OUTD = {}
for dn, dc in (('PV loss', 0), ('MD gain loss', 1), ('recurrent E loss', 2)):
    keep = np.isin(cls, [dc, 3]); y = np.where(cls[keep] == dc, 0, 1); g = net[keep]; Xa = X[keep]; Yh = np.eye(2)[y]
    single = {k: np.zeros(len(y), int) for k in MEAS}; b4 = {pn: np.zeros(len(y), int) for pn in POOLS}; selc = {pn: {} for pn in POOLS}; nf = 0
    for u in np.unique(g):
        te = g == u; tr = ~te; mu = Xa[tr].mean(0); sd = Xa[tr].std(0) + 1e-9; Zs = (Xa - mu) / sd; nf += 1
        for k in MEAS: single[k][te] = fit_predict(Zs[tr], Yh[tr], y[tr], g[tr], [CAND.index(k)], Zs[te], 2)
        for pn, pk in POOLS.items():
            sel = forward4(Zs[tr], Yh[tr], y[tr], g[tr], set(CAND.index(k) for k in pk)); b4[pn][te] = fit_predict(Zs[tr], Yh[tr], y[tr], g[tr], sel, Zs[te], 2)
            MODELS[dn+'|'+pn+'|'+u]=dict(LAST_MODEL,selected=[CAND[c] for c in sel],mean=mu.tolist(),sd=sd.tolist(),test_indices=np.flatnonzero(te).tolist(),class_mask=np.flatnonzero(keep).tolist(),labels=y[te].tolist(),predictions=b4[pn][te].tolist())
            for c in sel: selc[pn][CAND[c]] = selc[pn].get(CAND[c], 0) + 1
    # within-network effect: (deficit window mean - healthy window mean) / healthy window SD, per network, deficit states of one network averaged
    eff = {}
    for k in MEAS:
        j = names.index(k); v = []
        for u in NETS:
            sd_ = [i for i in range(len(STATES)) if net[i] == u and cls[i] == dc]; sh_ = [i for i in range(len(STATES)) if net[i] == u and cls[i] == 3]
            if sd_ and sh_: v.append(np.mean([(R['nanmean'][ri[i], j] - R['nanmean'][ri[sh_[0]], j]) / (R['nanstd'][ri[sh_[0]], j] + 1e-30) for i in sd_]))
        v = np.array(v); md = float(np.median(v)); eff[k] = dict(median_sd=md, n_networks=len(v), n_same_sign=int((np.sign(v) == np.sign(md)).sum()) if md != 0 else 0)
    OUTD[dn] = dict(n_deficit_states=int((y == 0).sum()), n_healthy_states=int((y == 1).sum()), n_networks_with_deficit=len(set(g[y == 0])), n_folds=nf,
                    best4_balanced_accuracy={pn: balacc(b4[pn], y, 2) for pn in POOLS}, best4_selection_fraction={pn: {k: c / nf for k, c in sorted(selc[pn].items(), key=lambda kv: -kv[1])} for pn in POOLS},
                    single_measure_balanced_accuracy={k: balacc(single[k], y, 2) for k in MEAS}, effect=eff)
    print(dn, OUTD[dn]['best4_balanced_accuracy'], flush=True)
json.dump(dict(id='J3_RECOUNT_READ_IMPORTANCE_20261119', n_states=len(STATES), n_networks=len(NETS), n_measures=len(MEAS), deficits=OUTD,models=MODELS,candidates=CAND,states=STATES), open(OUT, 'w'), indent=1)
