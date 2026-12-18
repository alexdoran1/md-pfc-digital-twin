"""Schmitt 2017 Fig 3a-d model analogues, NUMBERS ONLY (no figure). Run on workpc:
  OMP_NUM_THREADS=1 nice -n 10 python schmitt_fig3.py {a|b|c|d} OUT.json [nets] [--workers 6]
Reuses: interaction_measures.granger_causal_density / smoothed_spike_signal / spike_transfer_function (added 2026-11-15; the last wraps
md_pfc_ccg_excess); window logic from rest_vs_task.py (delay 420-720, cue 20-320 substeps; rest segments from substep 500 on).
Mapping: RS = PFC E, FS = PV, MD = md1+md2. Dumps: task FIG1V2VOL_G3_<net>_E13_20261111 (first 256 trials), rest FIG1RESTFIX_G3_<net>_E13_20261112.
"""
import sys, os, json, time
import numpy as np
from scipy import stats
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))
import interaction_measures as im
ROOT = os.path.expanduser('~/remote-work/ZFINAL_20261001/scratchpad/fig1/')
ORIG = ['s456', 's1013', 's1014', 's1018', 's1022', 's1023']
ALL = ORIG + ['s%d' % i for i in range(1001, 1013)]
NT = 256
SEG = 250                    # 500 ms at 2 ms substeps (Schmitt Methods p.16: 500 ms segments)
WIN = {'cue': (170, 420), 'delay': (420, 670)}
NSUB, NCELL, NSEG = int(os.environ.get("SCH_NSUB", 40)), 13, 128
MAXORD = 12
MINHZ = 0.5
FWHMS = (5.0, 11.774)        # primary: FWHM 5 ms; sensitivity: sigma 5 ms (FWHM 11.77 ms)


# [2026-11-15 add-only] SCH_SRC=older: the same measures on the older dual-context networks (SPIKING_MODEL tree), from train.py --audit_comp_probe
# COMP_PROBE_DUMP=1 dumps: task = schtask_<run>_* (comp_probe_dump_RDM_task.npz + _HL_task.npz, 256 trials each, both contexts pooled and shuffled with a
# fixed seed), rest = schrest_<run>_* (cue and stimulus inputs zeroed, trial stretched to 2250 substeps, 128 trials per context). Same windows and estimators.
SRC = os.environ.get('SCH_SRC', 'g3')
OLD = os.path.expanduser('~/remote-work/SPIKING_MODEL/scripts/OUTPUT/comp_probe/')


def _seed(n):
    import zlib
    return int(n[1:]) if n[1:].isdigit() else zlib.crc32(n.encode()) % (2 ** 31)


def _old(pfx, n, keys):
    import glob as _g
    d = sorted(_g.glob(OLD + '%s_%s_2*/' % (pfx, n)))[-1]
    Z = [np.load(d + 'comp_probe_dump_%s.npz' % c) for c in ('RDM_task', 'HL_task')]
    ks = [k for k in keys if all(k in z.files for z in Z)]
    out = {k: np.concatenate([z[k] for z in Z], axis=1) for k in ks}
    o = np.random.default_rng(_seed(n)).permutation(next(iter(out.values())).shape[1])
    return {k: v[:, o] for k, v in out.items()}


def task_dump(n, keys):
    if SRC == 'older':
        return {k: v[:, :NT] for k, v in _old('schtask', n, keys).items()}
    return load('FIG1V2VOL_G3_%s_E13_20261111.npz' % n, keys)


def rest_dump(n, key='spike_e'):
    if SRC == 'older':
        return _old('schrest', n, [key])[key]
    return np.load(ROOT + 'FIG1RESTFIX_G3_%s_E13_20261112.npz' % n)[key]


def panel_a_dumps(nets):
    """Fig 3a from the dumps themselves (older networks have no REST_VS_TASK json): task rate in cue 20-320 and delay 420-720 substeps vs the rest
    rate over substeps 500-2250 (rest_vs_task.py windows)."""
    per, res = {}, {}
    for n in nets:
        T = task_dump(n, ['spike_e', 'spike_pv', 'spike_md1', 'spike_md2'])
        for ep, (a, b) in (('cue', (20, 320)), ('delay', (420, 720))):
            per.setdefault(n, {})[ep] = {'task': {p: float(T['spike_' + p][a:b].mean() * 500) for p in ('e', 'pv', 'md1', 'md2')}}
        R = {p: float(rest_dump(n, 'spike_' + p)[500:].mean() * 500) for p in ('e', 'pv', 'md1', 'md2')}
        for ep in ('cue', 'delay'):
            per[n][ep]['rest'] = R
            for c in ('task', 'rest'):
                per[n][ep][c]['md'] = 0.5 * (per[n][ep][c]['md1'] + per[n][ep][c]['md2'])
    for ep in ('cue', 'delay'):
        for pop, nm in (('e', 'RS'), ('pv', 'FS'), ('md', 'MD')):
            pc = {n: pct(per[n][ep]['task'][pop], per[n][ep]['rest'][pop]) for n in nets}
            res['%s_%s' % (nm, ep)] = dict(per_net=pc, **ci95(list(pc.values())))
    return {'rates_hz': per, 'windows_substeps': {'cue': [20, 320], 'delay': [420, 720], 'rest': [500, 2250]}, 'pct_change_vs_rest': res}


def ci95(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    n = len(v)
    if n < 2:
        return dict(mean=float(v.mean()) if n else None, lo=None, hi=None, n=n)
    m = v.mean(); h = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)
    return dict(mean=float(m), lo=float(m - h), hi=float(m + h), n=n)


def load(f, keys):
    z = np.load(ROOT + f, allow_pickle=True)
    return {k: z[k][:, :NT] for k in keys}


def pct(a, b):
    return 100.0 * (a / b - 1.0)


# ---------------- panel a ----------------
def panel_a(nets):
    P = os.path.join(HERE, 'data')
    per = {}
    for ep in ('cue', 'delay'):
        d = json.load(open(os.path.join(P, 'REST_VS_TASK_PLOTDATA_KLFP_RESTFIX_%s_ALLNET.json' % ep.upper())))
        for n in nets:
            r = d['nets'][n]
            for cond in ('task', 'rest'):
                h = {p: r[cond]['rates_hz'][p]['hz'] for p in ('e', 'pv', 'md1', 'md2')}
                h['md'] = 0.5 * (h['md1'] + h['md2'])
                per.setdefault(n, {}).setdefault(ep, {})[cond] = h
    res = {}
    for ep in ('cue', 'delay'):
        for pop, nm in (('e', 'RS'), ('pv', 'FS'), ('md', 'MD')):
            pc = {n: pct(per[n][ep]['task'][pop], per[n][ep]['rest'][pop]) for n in nets}
            res['%s_%s' % (nm, ep)] = dict(per_net=pc, **ci95(list(pc.values())))
    return {'rates_hz': per, 'windows_substeps': {'cue': [20, 320], 'delay': [420, 720]}, 'pct_change_vs_rest': res}


# ---------------- GC machinery ----------------
def smooth_cut(spk, tr, cells, fwhm):
    x = spk[:, tr][:, :, cells].astype(np.float32)           # [T, ntr, ncell]; full trace smoothed before cutting
    return im.smoothed_spike_signal(x, fwhm_ms=fwhm).astype(np.float32)


def cell_pool(spk_task, spk_rest, minhz=MINHZ):
    """E cells with rate >= minhz in the rest, cue and delay segments (pool-wide)"""
    r_rest = spk_rest[500:, :NT].mean(axis=(0, 1)) * 500
    r_c = spk_task[WIN['cue'][0]:WIN['cue'][1]].mean(axis=(0, 1)) * 500
    r_d = spk_task[WIN['delay'][0]:WIN['delay'][1]].mean(axis=(0, 1)) * 500
    return np.where((r_rest >= minhz) & (r_c >= minhz) & (r_d >= minhz))[0]


def summarize_gc(res, ords, rad, ref):
    out = {}
    for f in res:
        d = {c: float(np.mean(v)) for c, v in res[f].items()}
        out['fwhm_%g' % f] = {'density_mean': d,
                              'density_per_subset': {c: [float(x) for x in v] for c, v in res[f].items()},
                              'pct_vs_' + ref: {c: pct(d[c], d[ref]) for c in d if c != ref},
                              'pct_vs_%s_mean_of_subsets' % ref: {c: float(np.mean([pct(a, b) for a, b in zip(res[f][c], res[f][ref])])) for c in d if c != ref},
                              'order_mean': {c: float(np.mean(v)) for c, v in ords[f].items()},
                              'spectral_radius_max': float(np.max(rad[f]))}
    return out


def shuffle_cells(x, rng):
    """x [T, nseg, ncell] -> each cell's segments permuted independently (keeps each cell's own autocorrelation, destroys cross-cell dependence): the finite-sample-bias null"""
    y = x.copy()
    for k in range(x.shape[2]):
        y[:, :, k] = x[:, rng.permutation(x.shape[1]), k]
    return y


def gcd(x, f_null=None):
    r = im.granger_causal_density(np.transpose(x, (2, 0, 1)), max_order=MAXORD)
    return r['density'], r['order'], r['spectral_radius']


def net_b(n):
    t0 = time.time()
    task = task_dump(n, ['spike_e'])['spike_e']
    rest = rest_dump(n, 'spike_e')
    pool = cell_pool(task, rest)
    rng = np.random.default_rng(_seed(n)); rn = np.random.default_rng(99)
    names = list(WIN) + ['rest']
    res = {f: {c: [] for c in names} for f in FWHMS}; ords = {f: {c: [] for c in names} for f in FWHMS}; rad = {f: [] for f in FWHMS}
    nul = {c: [] for c in names}; cor = {c: [] for c in names}
    for s in range(NSUB):
        cells = np.sort(rng.choice(pool, NCELL, replace=False)); tr = np.sort(rng.choice(NT, NSEG, replace=False))
        rtr = rng.integers(0, rest.shape[1] if SRC == 'older' else NT, NSEG); rst = rng.integers(500, 2250 - SEG + 1, NSEG)
        for f in FWHMS:
            sm = smooth_cut(task, tr, cells, f)
            seg = {c: sm[a:b] for c, (a, b) in WIN.items()}
            xr = im.smoothed_spike_signal(rest[:, rtr][:, :, cells].astype(np.float32), fwhm_ms=f)
            seg['rest'] = np.stack([xr[st:st + SEG, i] for i, st in enumerate(rst)], axis=1)
            if os.environ.get('SCH_DEMEAN') == '1':   # remove each cell's across-segment mean time course (the cue-locked evoked part) in every condition
                seg = {c: v - v.mean(axis=1, keepdims=True) for c, v in seg.items()}
            for c in names:
                d, o, r_ = gcd(seg[c])
                res[f][c].append(d); ords[f][c].append(o); rad[f].append(r_)
                if f == FWHMS[0]:
                    dn = gcd(shuffle_cells(seg[c], rn))[0]
                    nul[c].append(dn); cor[c].append(d - dn)
    out = summarize_gc(res, ords, rad, 'rest')
    mc = {c: float(np.mean(v)) for c, v in cor.items()}
    out['fwhm_5']['bias_null_density_mean'] = {c: float(np.mean(v)) for c, v in nul.items()}
    out['fwhm_5']['corrected_density_mean'] = mc
    out['fwhm_5']['corrected_pct_vs_rest'] = {c: pct(mc[c], mc['rest']) for c in mc if c != 'rest'}
    return n, {'pool_cells': int(len(pool)), 'gc': out, 'secs': time.time() - t0}


# ---------------- panel c ----------------
def rates_win(d, a=420, b=720):
    r = {'e': d['spike_e'][a:b].mean() * 500, 'pv': d['spike_pv'][a:b].mean() * 500,
         'md': 0.5 * (d['spike_md1'][a:b].mean() + d['spike_md2'][a:b].mean()) * 500}
    return {k: float(v) for k, v in r.items()}


def net_c(n):
    t0 = time.time()
    K = ['spike_e', 'spike_pv', 'spike_md1', 'spike_md2']
    if SRC == 'older':   # [2026-11-16 add-only] older 6 (slide 6 set): schc_{intact,sup,act}_<run> dumps, same seed and same fixed permutation, so trials pair across arms
        D = {k: {q: v[:, :NT] for q, v in _old(p, n, K).items()} for k, p in (('intact', 'schc_intact'), ('suppress', 'schc_sup'), ('activate', 'schc_act'))}
        rest = rest_dump(n, 'spike_e'); task = D['intact']['spike_e']
    else:
        arms = {'intact': 'LC_G3_%s_intact.npz' % n, 'suppress': 'LC_G3_%s_mdsil_delay.npz' % n, 'activate': 'SF_G3_%s_act0.02.npz' % n}
        D = {k: load(f, K) for k, f in arms.items() if os.path.exists(ROOT + f)}
        rest = np.load(ROOT + 'FIG1RESTFIX_G3_%s_E13_20261112.npz' % n)['spike_e']
        task = load('FIG1V2VOL_G3_%s_E13_20261111.npz' % n, ['spike_e'])['spike_e']
    rates = {k: rates_win(v) for k, v in D.items()}
    rate_pct = {k: {p: pct(rates[k][p], rates['intact'][p]) for p in rates[k]} for k in D if k != 'intact'}
    pool = cell_pool(task, rest)            # defined on the intact dumps; the same cells and trials are used in every arm
    rng = np.random.default_rng(_seed(n))
    res = {5.0: {k: [] for k in D}}; ords = {5.0: {k: [] for k in D}}; rad = {5.0: []}
    for s in range(NSUB):
        cells = np.sort(rng.choice(pool, NCELL, replace=False)); tr = np.sort(rng.choice(NT, NSEG, replace=False))
        for k in D:
            x = smooth_cut(D[k]['spike_e'], tr, cells, 5.0)[420:670]
            r = im.granger_causal_density(np.transpose(x, (2, 0, 1)), max_order=MAXORD)
            res[5.0][k].append(r['density']); ords[5.0][k].append(r['order']); rad[5.0].append(r['spectral_radius'])
    return n, {'rates_hz': rates, 'rate_pct_vs_intact': rate_pct, 'gc': summarize_gc(res, ords, rad, 'intact'), 'pool_cells': int(len(pool)), 'secs': time.time() - t0}


# ---------------- panel d ----------------
def net_d(n):
    t0 = time.time()
    z = task_dump(n, ['spike_e', 'spike_md1', 'spike_md2'])
    a, b = 420, 720
    E = z['spike_e'][a:b]; M = np.concatenate([z['spike_md1'][a:b], z['spike_md2'][a:b]], axis=2)
    pe = np.where(E.mean(axis=(0, 1)) * 500 >= MINHZ)[0]; pm = np.where(M.mean(axis=(0, 1)) * 500 >= MINHZ)[0]
    rng = np.random.default_rng(_seed(n))
    lag_f, lag_b = (1, 2, 3, 4, 5), (-1, -2, -3, -4, -5)
    keys = ['pfc_to_md', 'md_to_pfc']
    out = {k + s: [] for k in keys for s in ('', '_acausal', '_ratio')}
    for s in range(17):
        for key, (pre, npre, post, npost, pool_a, pool_b) in {'pfc_to_md': (E, 11, M, 10, pe, pm), 'md_to_pfc': (M, 15, E, 18, pm, pe)}.items():
            ia = np.sort(rng.choice(pool_a, min(npre, len(pool_a)), replace=False)); ib = np.sort(rng.choice(pool_b, min(npost, len(pool_b)), replace=False))
            A = pre[:, :, ia].astype(np.float32); B = post[:, :, ib].astype(np.float32)
            r = im.spike_transfer_function(A, B, lags=lag_f); ra = im.spike_transfer_function(A, B, lags=lag_b)
            out[key].append(r['tf_mean']); out[key + '_acausal'].append(ra['tf_mean'])
            ok = r['n_pre'] >= 20
            out[key + '_ratio'].append(float(r['C'][ok].sum() / max(r['E'][ok].sum(), 1e-9) - 1.0) if ok.any() else float('nan'))
    return n, {'session_values': out, 'mean': {k: float(np.nanmean(v)) for k, v in out.items()}, 'secs': time.time() - t0}


if __name__ == '__main__':
    mode, outf = sys.argv[1], sys.argv[2]
    nets = sys.argv[3].split(',') if len(sys.argv) > 3 and not sys.argv[3].startswith('--') else (ORIG if mode == 'c' else ALL)
    W = int(sys.argv[sys.argv.index('--workers') + 1]) if '--workers' in sys.argv else 6
    t0 = time.time()
    if mode == 'a':
        R = panel_a_dumps(nets) if SRC == 'older' else panel_a(nets)
    else:
        fn = {'b': net_b, 'c': net_c, 'd': net_d}[mode]
        with Pool(min(W, len(nets))) as p:
            per = dict(p.map(fn, nets, chunksize=1))
        R = {'per_net': per, 'summary': {}}
        if mode == 'b':
            for f in next(iter(per.values()))['gc']:
                for c in ('cue', 'delay'):
                    v = {n: per[n]['gc'][f]['pct_vs_rest'][c] for n in per}
                    R['summary']['%s_%s' % (f, c)] = dict(per_net=v, **ci95(list(v.values())))
                    if f == 'fwhm_5':
                        v = {n: per[n]['gc'][f]['corrected_pct_vs_rest'][c] for n in per}
                        R['summary']['%s_%s_biascorrected' % (f, c)] = dict(per_net=v, **ci95(list(v.values())))
        if mode == 'c':
            for arm in ('suppress', 'activate'):
                for p in ('e', 'pv', 'md'):
                    v = {n: per[n]['rate_pct_vs_intact'][arm][p] for n in per if arm in per[n]['rate_pct_vs_intact']}
                    R['summary']['rate_%s_%s' % (arm, p)] = dict(per_net=v, **ci95(list(v.values())))
                v = {n: per[n]['gc']['fwhm_5']['pct_vs_intact'][arm] for n in per if arm in per[n]['gc']['fwhm_5']['pct_vs_intact']}
                R['summary']['gc_%s' % arm] = dict(per_net=v, **ci95(list(v.values())))
        if mode == 'd':
            for k in per[nets[0]]['mean']:
                v = {n: per[n]['mean'][k] for n in per}
                R['summary'][k] = dict(per_net=v, **ci95(list(v.values())))
    R['_secs'] = time.time() - t0
    json.dump(R, open(outf, 'w'), indent=1)
    print('done', mode, outf, '%.0f s' % R['_secs'])
