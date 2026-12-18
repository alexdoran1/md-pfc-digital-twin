"""Stimulate-and-watch read: can the answer to the treatment train tell the faults apart?

Rule frozen in CLAUDE_STIM_AND_WATCH_READ_PINS_20261126 before any feature was computed.
Features are changes from each network's own no-current read to its read under the half-strength
absolute-clock 130 Hz train, both fields, same trials, same contact. Measures come from the canonical
interaction_measures.py only. One shrinkage LDA, fitted on the fixed training half, applied once.
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, '/var/tmp/alexdoran_pathmark_20261125')
import interaction_measures as IM  # noqa: E402
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # noqa: E402

FS = 500.0
ARC = '/var/tmp/alexdoran_paper1_finish_20261126'
MINE = '/var/tmp/alexdoran_stimwatch_20261126'
NETS = ['s1001', 's1003', 's1011', 's1012', 's1013', 's1014', 's1015', 's1016',
        's1017', 's1018', 's1019', 's1020', 's1021', 's1023', 's456', 's7']
TRAIN = NETS[0::2]
TEST = NETS[1::2]
STATES = ['gain_half', 'pyr_synaptic_gain_loss', 'pv_output_hypo', 'intact']
SHORT = {'gain_half': 'gain', 'pyr_synaptic_gain_loss': 'recurrent',
         'pv_output_hypo': 'PV', 'intact': 'intact'}
BANDS = {'slow': (1.0, 8.0), 'fast': (13.0, 60.0)}
TOTAL = (1.0, 60.0)
FEATS = ['d_logP_pfc', 'd_logFS_pfc', 'd_logP_md', 'd_msc_fast']


def cell(net, state):
    if state in ('gain_half', 'intact'):
        tag = 'healthy' if state == 'intact' else 'gain_half'
        for pre in ('abs130_roster', 'abs130_pilot'):
            p = os.path.join(ARC, '%s_%s_%s' % (pre, net, tag))
            if os.path.isdir(p):
                return p
        return None
    for pre in ('abs130x_roster', 'abs130x_pilot'):
        p = os.path.join(MINE, '%s_%s_%s' % (pre, net, state))
        if os.path.isdir(p):
            return p
    return None


def fields(path, net, arm):
    f = os.path.join(path, 'MW_%s_%s.npz' % (net, arm))
    with np.load(f, allow_pickle=False) as z:
        return (np.asarray(z['field_pfc_mazzoni'], float),
                np.asarray(z['field_md_current'], float))


def spec(x, rng, noise, gain):
    """Mean PSD over trials and per-trial Fourier coefficients of one field [trials, samples]."""
    y = x * gain
    if noise > 0:
        y = y + rng.normal(0.0, noise * float(np.std(y)), size=y.shape)
    n = y.shape[1]
    blank = np.zeros(n, bool)
    Ps, Fs = [], []
    w = np.hanning(n)
    for t in range(y.shape[0]):
        fr, P = IM.interp_welch_psd(y[t], blank, fs=FS)
        Ps.append(P)
        Fs.append(np.fft.rfft(w * (y[t] - y[t].mean())))
    return fr, np.mean(Ps, axis=0), np.stack(Fs)[None], np.fft.rfftfreq(n, 1.0 / FS)


def arm_features(pf, md, rng, noise, gain):
    fr, Ppf, Fpf, ff = spec(pf, rng, noise, gain)
    _, Pmd, Fmd, _ = spec(md, rng, noise, gain)
    bpf = IM.band_powers(fr, Ppf, bands=BANDS, total=TOTAL)
    bmd = IM.band_powers(fr, Pmd, bands=BANDS, total=TOTAL)
    msc = IM.msc_from_spectra(Fpf, Fmd)[0]
    s = (ff >= BANDS['fast'][0]) & (ff < BANDS['fast'][1])
    return dict(logP_pfc=np.log(bpf['total']), logP_md=np.log(bmd['total']),
                logFS_pfc=np.log(bpf['abs']['fast'] / bpf['abs']['slow']),
                msc_fast=float(np.nanmean(msc[s])))


def features(net, state, variant):
    p = cell(net, state)
    if p is None:
        return None
    noise = 0.5 if variant == 'noise0p5' else 0.0
    gq = {'gain1p10': 1.10, 'gain0p90': 0.90}.get(variant, 1.0)
    rng = np.random.default_rng(0)
    pf0, md0 = fields(p, net, 'off')
    pf1, md1 = fields(p, net, 'q50')
    a = arm_features(pf0, md0, rng, noise, 1.0)
    b = arm_features(pf1, md1, rng, noise, gq)
    return {'d_logP_pfc': b['logP_pfc'] - a['logP_pfc'],
            'd_logFS_pfc': b['logFS_pfc'] - a['logFS_pfc'],
            'd_logP_md': b['logP_md'] - a['logP_md'],
            'd_msc_fast': b['msc_fast'] - a['msc_fast']}


def balacc(y, p, labels):
    rec = []
    for c in labels:
        m = (y == c)
        if m.sum():
            rec.append(float((p[m] == c).mean()))
    return float(np.mean(rec)) if rec else float('nan')


def balacc_ci(truth, pred, nets, labels, n=10000, seed=0):
    """Interval on balanced accuracy by resampling the TEST NETWORKS, each carrying all its own samples.

    Added after the read pins at the Fig 4 chat's request; it puts an interval on a statistic the pins
    had already fixed and does not change the bar, which applies to the point estimate as frozen.
    """
    truth, pred, nets = np.asarray(truth), np.asarray(pred), np.asarray(nets)
    uniq = np.array(sorted(set(nets.tolist())))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        pick = uniq[rng.integers(0, len(uniq), len(uniq))]
        m = np.concatenate([np.flatnonzero(nets == u) for u in pick])
        vals.append(balacc(truth[m], pred[m], labels))
    v = np.asarray(vals, float)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def fit_apply(tab, classes, variant):
    xs, ys, ns = [], [], []
    for net in TRAIN:
        for st in classes:
            v = tab.get((net, st, variant))
            if v:
                xs.append([v[k] for k in FEATS]); ys.append(SHORT[st]); ns.append(net)
    X, y = np.array(xs), np.array(ys)
    mu, sd = X.mean(0), X.std(0) + 1e-12
    clf = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').fit((X - mu) / sd, y)
    xs2, ys2, ns2 = [], [], []
    for net in TEST:
        for st in classes:
            v = tab.get((net, st, variant))
            if v:
                xs2.append([v[k] for k in FEATS]); ys2.append(SHORT[st]); ns2.append(net)
    X2, y2 = np.array(xs2), np.array(ys2)
    p2 = clf.predict((X2 - mu) / sd)
    labels = sorted(set(y.tolist()))
    conf = [[int(((y2 == a) & (p2 == b)).sum()) for b in labels] for a in labels]
    lo, hi = balacc_ci(y2, p2, ns2, labels)
    return dict(labels=labels, n_train=len(y), n_test=len(y2),
                bal_acc=balacc(y2, p2, labels), acc=float((p2 == y2).mean()),
                bal_lo=lo, bal_hi=hi,
                confusion=conf, test_nets=ns2, truth=y2.tolist(), pred=p2.tolist())


def loo(tab, classes, variant):
    xs, ys, ns = [], [], []
    for net in NETS:
        for st in classes:
            v = tab.get((net, st, variant))
            if v:
                xs.append([v[k] for k in FEATS]); ys.append(SHORT[st]); ns.append(net)
    X, y, ns = np.array(xs), np.array(ys), np.array(ns)
    pred = np.empty_like(y)
    for net in sorted(set(ns.tolist())):
        tr, te = ns != net, ns == net
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
        clf = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').fit((X[tr] - mu) / sd, y[tr])
        pred[te] = clf.predict((X[te] - mu) / sd)
    labels = sorted(set(y.tolist()))
    lo, hi = balacc_ci(y, pred, ns, labels)
    return dict(labels=labels, n=len(y), bal_acc=balacc(y, pred, labels),
                acc=float((pred == y).mean()), bal_lo=lo, bal_hi=hi,
                confusion=[[int(((y == a) & (pred == b)).sum()) for b in labels] for a in labels])


if '--ci' in sys.argv:
    # Reporting only: intervals and per-feature separation read off the ALREADY SCORED result file.
    # Nothing is refitted and no classifier is run again, so this adds no second scoring pass.
    res = os.path.join(MINE, 'STIM_WATCH_READ_20261126.json')
    out = json.load(open(res))
    for key in ('pair_clean', 'pair_noise0p5', 'pair_gain1p10', 'pair_gain0p90',
                'three_way', 'four_way'):
        r = out.get(key)
        if not r:
            continue
        lo, hi = balacc_ci(r['truth'], r['pred'], r['test_nets'], r['labels'])
        print('%-16s balanced accuracy %.3f [%.3f, %.3f] on %d samples'
              % (key, r['bal_acc'], lo, hi, r['n_test']))
    rows = out['rows']
    print()
    print('per-feature separation, gain versus recurrent, all networks with both states (descriptive)')
    for k in FEATS:
        g = [rows[r][k] for r in rows if r.endswith('|gain_half|clean') and rows[r]]
        e = [rows[r][k] for r in rows if r.endswith('|pyr_synaptic_gain_loss|clean') and rows[r]]
        g, e = np.array(g, float), np.array(e, float)
        auc = float(np.mean([(np.sign(a - b) + 1) / 2 for a in g for b in e]))
        print('  %-14s gain median %+0.4f, recurrent median %+0.4f, AUC %.3f (0.5 is no separation)'
              % (k, np.median(g), np.median(e), max(auc, 1 - auc)))
    sys.exit(0)

PEEK = '--peek' in sys.argv  # gate check 4 only: print the features of whatever cells exist, no classifier
VARIANTS = ['clean'] if PEEK else ['clean', 'noise0p5', 'gain1p10', 'gain0p90']
missing = [(n, s) for n in NETS for s in STATES if cell(n, s) is None]
have = [(n, s) for n in NETS for s in STATES if cell(n, s) is not None]
print('cells found %d of %d; missing: %s' % (len(have), len(NETS) * len(STATES),
                                             ', '.join('%s/%s' % (n, SHORT[s]) for n, s in missing) or 'none'))
need = [(n, s) for n in NETS for s in ('pv_output_hypo', 'pyr_synaptic_gain_loss') if cell(n, s) is None]
if need and not PEEK:
    print('REFUSING TO SCORE: the new roster is incomplete: %s'
          % ', '.join('%s/%s' % (n, SHORT[s]) for n, s in need))
    sys.exit(2)
if PEEK:
    ready = [n for n in NETS if cell(n, 'pv_output_hypo') or cell(n, 'pyr_synaptic_gain_loss')]
    for net, st in [(n, s) for n, s in have if n in ready]:
        v = features(net, st, 'clean')
        if v:
            print('  %-6s %-10s ' % (net, SHORT[st]) + ' '.join('%s %+0.4f' % (k, v[k]) for k in FEATS))
    sys.exit(0)

tab = {}
for variant in VARIANTS:
    for net, st in have:
        tab[(net, st, variant)] = features(net, st, variant)
    print('features done: %s' % variant)

print()
print('=' * 104)
print('FEATURES, clean, median over networks per class (change from no current to the train)')
print('=' * 104)
print('%-10s %8s  %18s %18s %18s %18s' % ('class', 'n', *FEATS))
for st in STATES:
    v = [tab[(n, st, 'clean')] for n in NETS if tab.get((n, st, 'clean'))]
    if not v:
        continue
    print('%-10s %8d  %18.4f %18.4f %18.4f %18.4f'
          % (SHORT[st], len(v), *[float(np.median([x[k] for x in v])) for k in FEATS]))

print()
print('=' * 104)
print('PRIMARY: gain loss versus recurrent loss, fitted on the training half, applied once to the test half')
print('=' * 104)
out = {'train': TRAIN, 'test': TEST, 'feats': FEATS,
       'rows': {'%s|%s|%s' % (n, s, v): tab[(n, s, v)] for (n, s, v) in tab}}
pair = ['gain_half', 'pyr_synaptic_gain_loss']
for variant in VARIANTS:
    r = fit_apply(tab, pair, variant)
    out['pair_' + variant] = r
    print('%-10s balanced accuracy %.3f [%.3f, %.3f] (plain %.3f) on %d test samples, bar 0.80 -> %s   confusion %s'
          % (variant, r['bal_acc'], r['bal_lo'], r['bal_hi'], r['acc'], r['n_test'],
             'PASS' if r['bal_acc'] >= 0.80 else 'FAIL', r['confusion']))
rl = loo(tab, pair, 'clean')
out['pair_loo'] = rl
print('%-10s balanced accuracy %.3f [%.3f, %.3f] over all %d networks (declared secondary)  confusion %s'
      % ('loo', rl['bal_acc'], rl['bal_lo'], rl['bal_hi'], rl['n'], rl['confusion']))

print()
print('THREE-WAY (gain, PV, recurrent) and FOUR-WAY (plus intact), test half, clean')
for name, cls in (('three', ['gain_half', 'pv_output_hypo', 'pyr_synaptic_gain_loss']),
                  ('four', STATES)):
    r = fit_apply(tab, cls, 'clean')
    out[name + '_way'] = r
    print('  %-6s labels %s balanced accuracy %.3f [%.3f, %.3f] on %d samples'
          % (name, r['labels'], r['bal_acc'], r['bal_lo'], r['bal_hi'], r['n_test']))
    for i, a in enumerate(r['labels']):
        print('     truth %-10s -> %s' % (a, '  '.join('%s %d' % (b, r['confusion'][i][j])
                                                       for j, b in enumerate(r['labels']))))
    rr = loo(tab, cls, 'clean')
    out[name + '_way_loo'] = rr
    print('     leave-one-out balanced accuracy %.3f [%.3f, %.3f] over %d samples'
          % (rr['bal_acc'], rr['bal_lo'], rr['bal_hi'], rr['n']))

res = os.path.join(MINE, 'STIM_WATCH_READ_20261126.json')
with open(res, 'w') as f:
    json.dump(out, f, indent=1, default=float)
print()
print('written %s' % res)
