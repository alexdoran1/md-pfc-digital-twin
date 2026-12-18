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
    return dict(labels=labels, n_train=len(y), n_test=len(y2),
                bal_acc=balacc(y2, p2, labels), acc=float((p2 == y2).mean()),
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
    return dict(labels=labels, n=len(y), bal_acc=balacc(y, pred, labels),
                acc=float((pred == y).mean()),
                confusion=[[int(((y == a) & (pred == b)).sum()) for b in labels] for a in labels])


def mechanism_response():
    from hashlib import sha256
    from pathlib import Path
    from sklearn.linear_model import LogisticRegression

    pair = ['gain_half', 'pyr_synaptic_gain_loss']
    keys = ['md2_hz', 'gain', 'recurrence', 'pv', 'som', 'log_som_pv', 'log_som_slow_over_field']
    source = {}
    for net in NETS:
        for state in STATES:
            root = cell(net, state)
            if root is None:
                continue
            root = Path(root)
            assert json.loads((root / 'exit.json').read_text())['exit'] == 0, root
            reference = None
            for arm in ('off', 'q25', 'q50', 'q100'):
                path = root / f'MW_{net}_{arm}.npz'
                if not path.exists():
                    continue
                with np.load(path, allow_pickle=False) as z:
                    meta = json.loads(z['meta'].item())
                    assert meta['net'] == net and meta['label'] == arm
                    assert meta['seed0'] == 95700000 and meta['window'] == [420, 720]
                    assert meta['n_trials'] == 256 and meta['pops'] == ['E', 'PV', 'SOM', 'VIP', 'MD1', 'MD2']
                    assert (meta['fault'] or 'intact') == state
                    if arm != 'off':
                        assert meta['abs130_scale'] == int(arm[1:]) / 100
                    trial = tuple(z[k].tobytes() for k in ('cue', 'ctxhl', 'lab', 'tc', 'instructed_modality'))
                    if reference is None:
                        reference = trial
                    assert trial == reference
                    c, r = z['curr'], z['resid']
                    g, m = z['g'], z['md_emitted'][:, 2, 1]
                    assert c.shape == (256, 300, 6, 6) and m.shape == (256,)
                    pv = -np.mean(c[..., 0, 1], dtype=float)
                    som = -np.mean(c[..., 0, 2], dtype=float)
                    s = -np.asarray(c[..., 0, 2], float)
                    f = np.asarray(z['field_pfc_mazzoni'], float)
                    fr = np.fft.rfftfreq(300, 1 / FS)
                    w = np.hanning(300)
                    def ps(x, low, high):
                        a = np.fft.rfft((x - x.mean(1, keepdims=True)) * w, axis=1)
                        return np.mean(np.sum(abs(a[:, (fr >= low) & (fr < high)])**2, axis=1))
                    vals = [m.mean() / (128 * 0.6), g.mean(dtype=float),
                            np.mean(c[..., 0, 0] + r[..., 0], dtype=float), pv, som,
                            np.log(som / pv), np.log(ps(s, 1, 8) / ps(f, 1, 60))]
                source[net, state, arm] = dict(values=dict(zip(keys, map(float, vals))),
                                               path=str(path), sha256=sha256(path.read_bytes()).hexdigest(),
                                               trial_sha256=sha256(b''.join(trial)).hexdigest(),
                                               severity=meta['sev'])
    nets = [n for n in NETS if all((n, s, 'off') in source for s in pair)]
    assert len(nets) == 15
    for n in NETS:
        assert len({v['trial_sha256'] for (nn, _, _), v in source.items() if nn == n}) == 1
    changes = {k: {x: v['values'][x] - source[k[0], k[1], 'off']['values'][x] for x in keys}
               for k, v in source.items() if k[2] != 'off'}

    def score(classes, selector, features_for, logistic=False, fixed=False):
        rows = [(n, s) for n in NETS for s in classes if (n, s, 'off') in source]
        if list(classes) == pair:
            rows = [(n, s) for n, s in rows if n in nets]
        predictions = []
        for held in ([TEST] if fixed else [[n] for n in NETS]):
            training = [k for k in rows if k[0] not in held]
            test = [k for k in rows if k[0] in held]
            if not test:
                continue
            x = np.array([features_for(*k) for k in training])
            test_x = np.array([features_for(*k) for k in test])
            scale = x.std(0)
            scale[scale == 0] = 1
            center = x.mean(0)
            model = (LogisticRegression(class_weight='balanced', random_state=0)
                     if logistic else LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto'))
            model.fit((x - center) / scale, [selector(s) for _, s in training])
            y = model.predict((test_x - center) / scale)
            predictions.extend([dict(net=n, state=s, truth=selector(s), prediction=str(p))
                                for (n, s), p in zip(test, y)])
        labels = sorted({p['truth'] for p in predictions})
        confusion = [[sum(p['truth'] == a and p['prediction'] == b for p in predictions)
                      for b in labels] for a in labels]
        recall = [r[i] / sum(r) for i, r in enumerate(confusion)]
        return dict(balanced_accuracy=np.mean(recall), recalls=dict(zip(labels, recall)),
                    confusion=confusion, predictions=predictions)

    def a(n, s):
        return [changes[n, s, 'q50'][k] for k in keys[:4]]
    def b(n, s):
        return [changes[n, s, 'q50']['log_som_pv']]
    def pv_off(n, s):
        return [source[n, s, 'off']['values']['log_som_pv']]
    pv_label = lambda s: 'PV' if s == 'pv_output_hypo' else 'other'
    out = dict(source={'|'.join(k): v for k, v in source.items()},
               changes={'|'.join(k): v for k, v in changes.items()}, results={})
    for name, states, labeler, fn, logistic in (
        ('A_stage1', STATES, pv_label, pv_off, True),
        ('A_stage2', pair, str, a, False),
        ('B_som', pair, str, b, True),
    ):
        out['results'][name] = {split: score(states, labeler, fn, logistic=logistic, fixed=fixed)
                                for split, fixed in [('grouped_loo', False), ('original_half', True)]}
    boot = np.random.default_rng(0).integers(len(nets), size=(10000, len(nets)))
    vals = np.array([[changes[n, pair[0], 'q50'][k] - changes[n, pair[1], 'q50'][k] for k in keys] for n in nets])
    contrast = np.vstack([np.median(vals, axis=0), *np.percentile(np.median(vals[boot], axis=1), [2.5, 97.5], axis=0)])
    out['q50_paired_contrast'] = dict(zip(keys, contrast.T.tolist()))
    out['q25_availability'] = {s: [n for n in NETS if (n, s, 'q25') in source] for s in STATES}
    for _, _, arm in changes:
        assert arm in ('q25', 'q50', 'q100')
    for k, row in out['changes'].items():
        row['gain_per_md2_hz'] = row['gain'] / row['md2_hz'] if abs(row['md2_hz']) > 1e-9 else None
        row['recurrence_per_gain'] = row['recurrence'] / row['gain'] if abs(row['gain']) > 1e-9 else None
    path = Path(MINE) / 'CODEX_C86_MECHANISM_20261126.json'
    with path.open('x') as stream:
        json.dump(out, stream, indent=1, allow_nan=False)
    print(json.dumps(dict(q25=out['q25_availability'], paired=out['q50_paired_contrast'],
                          scores={k: {s: r['balanced_accuracy'] for s, r in v.items()} for k, v in out['results'].items()})))


def dose_step_response():
    from pathlib import Path
    from scipy.signal import welch
    from sklearn.linear_model import LogisticRegression

    events = [json.loads(s) for s in (Path(ARC) / 'C86_DOSE_STEP_EVENTS_20261126.jsonl').read_text().splitlines()]
    assert events[-1]['status'] == 'complete'
    assert any(r.get('status') == 'both_pilots_passed' for r in events)
    acquired = {r['net']: Path(r['path']) for r in events if 'net' in r}
    nets = [n for n in NETS if n != 's1011']
    assert set(acquired) == set(nets) and len(nets) == 15
    states = ['gain_half', 'pyr_synaptic_gain_loss']
    source = {}
    rows = {}
    from hashlib import sha256

    for net in nets:
        for state in states:
            d50 = Path(cell(net, state))
            d25 = d50 if state == states[0] else acquired[net]
            paths = [d25 / f'MW_{net}_q25.npz', d50 / f'MW_{net}_q50.npz']
            signals = []
            trial = None
            for p, dose in zip(paths, (.25,.50)):
                with np.load(p, allow_pickle=False) as a:
                    m = json.loads(a['meta'].item())
                    assert m['net'] == net and m['fault'] == state and m['abs130_scale'] == dose
                    new_trial = tuple(a[k].tobytes() for k in ('cue','ctxhl','lab','tc','instructed_modality'))
                    if trial is None:
                        trial = new_trial
                    assert trial == new_trial
                    f = np.asarray(a['field_pfc_mazzoni'], float)
                    assert f.shape==(256,300) and np.isfinite(f).all()
                    signals.append(f)
            source[net,state] = {str(p):sha256(p.read_bytes()).hexdigest() for p in paths}
            for variant in ('clean','noise0p5','gain1p10','gain0p90'):
                rng = np.random.default_rng(0)
                values = []
                for i,x in enumerate(signals):
                    y = x * ({'gain1p10':1.10,'gain0p90':.90}.get(variant,1.0) if i else 1.)
                    if variant=='noise0p5':
                        y = y+rng.normal(0.,.5*y.std(),y.shape)
                    fr, ps = welch(y, fs=FS, window='hann', nperseg=300, noverlap=0,
                                   detrend='constant',axis=-1)
                    b = IM.band_powers(fr, ps.mean(0), bands=BANDS, total=TOTAL)
                    values.append(np.log(b['abs']['fast']/b['abs']['slow']))
                rows[net,state,variant] = values[1]-values[0]

    def fit_rows(family, variants):
        labels = np.tile(states, len(nets))
        ids = np.repeat(nets,2)
        p = {v:[] for v in variants}
        masks = [np.isin(ids,TEST)] if family == 'original_half' else [ids==n for n in nets]
        for mask in masks:
            for setting in variants:
                feature, training = setting.split(':')
                x = np.array([rows[n,s,training] for n,s in zip(ids,labels)])[:,None]
                y = np.array([rows[n,s,feature] for n,s in zip(ids,labels)])[:,None]
                center, scale = x[~mask].mean(0), x[~mask].std(0)
                scale[scale == 0] = 1
                model = LogisticRegression(class_weight='balanced',random_state=0)
                model.fit((x[~mask]-center)/scale,labels[~mask])
                for n,s,guess in zip(ids[mask],labels[mask],model.predict((y[mask]-center)/scale)):
                    p[setting].append(dict(net=str(n),truth=str(s),guess=str(guess)))
        for setting, predictions in p.items():
            confusion = [[sum(r['truth']==a and r['guess']==b for r in predictions) for b in states] for a in states]
            recalls = [row[i]/sum(row) for i,row in enumerate(confusion)]
            grouped = {n:[r['truth']==r['guess'] for r in predictions if r['net']==n] for n in sorted(set(v['net'] for v in predictions))}
            v = np.array(list(grouped.values()),float)
            assert v.shape==(len(grouped),2)
            draw = np.random.default_rng(0).integers(len(v),size=(10000,len(v)))
            p[setting]=dict(balanced_accuracy=float(np.mean(recalls)), recalls=dict(zip(states,recalls)),
                            confusion=confusion,predictions=predictions,interval=np.percentile(v[draw].mean((1,2)),[2.5,97.5]).tolist())
        return p

    variants = ['clean:clean','noise0p5:clean','noise0p5:noise0p5','gain1p10:clean','gain0p90:clean']
    out=dict(files={'|'.join(k):v for k,v in source.items()},
             rows={'|'.join(k):v for k,v in rows.items()},
             fits={split:fit_rows(split,variants) for split in ('grouped_loo','original_half')})
    path=Path(MINE)/'CODEX_C86_DOSE_STEP_20261126.json'
    with path.open('x') as stream:
        json.dump(out,stream,indent=1,allow_nan=False)
    print(json.dumps({k:{v:r['balanced_accuracy'] for v,r in x.items()} for k,x in out['fits'].items()}))


if '--dose-step' in sys.argv:
    dose_step_response()
    sys.exit(0)


def md_response():
    from pathlib import Path
    path = Path(MINE)
    assert (path / 'CODEX_C86_DOSE_STEP_20261126.json').is_file()
    held_data = json.loads((path / 'STIM_WATCH_READ_20261126.json').read_text())['rows']
    keys = ('d_logP_md','d_msc_fast')
    states = ('gain_half','pyr_synaptic_gain_loss')
    nets = [n for n in NETS if n != 's1011']
    yn = np.tile(states,len(nets))
    group = np.repeat(nets,2)
    matrix = {}
    for variant in ('clean','noise0p5','gain1p10','gain0p90'):
        matrix[variant] = np.array([[held_data[f'{n}|{s}|{variant}'][k] for k in keys]
                                    for n,s in zip(group,yn)])
    out = {}
    for name, masks in [('grouped_loo',[group==n for n in nets]),
                        ('original_half',[np.isin(group,TEST)])]:
        out[name] = {}
        for variant,data in matrix.items():
            rows=[]
            x=matrix['clean']
            for mask in masks:
                a=x[~mask];mu=a.mean(0);sd=a.std(0)+1e-12
                clf=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto').fit((a-mu)/sd,yn[~mask])
                y=clf.predict((data[mask]-mu)/sd)
                rows.extend(dict(net=str(n),label=str(s),guess=str(g)) for n,s,g in zip(group[mask],yn[mask],y))
            correct = np.array([[r['label']==r['guess'] for r in rows if r['net']==n]
                                for n in sorted(set(r['net'] for r in rows))])
            assert correct.shape[1]==2
            boot = np.random.default_rng(0).integers(len(correct),size=(10000,len(correct)))
            out[name][variant]=dict(accuracy=float(correct.mean()),
                                    interval=np.percentile(correct[boot].mean((1,2)),[2.5,97.5]).tolist(),
                                    recall=dict(zip(states,correct.mean(0).tolist())),rows=rows)
    with (path/'CODEX_C86_MD_SIDE_20261126.json').open('x') as stream:
        json.dump(dict(source='STIM_WATCH_READ_20261126.json',features=keys,results=out),stream,indent=1)
    print(json.dumps({s:{k:v['accuracy'] for k,v in t.items()} for s,t in out.items()}))


if '--md-response' in sys.argv:
    md_response()
    sys.exit(0)


if '--mechanism' in sys.argv:
    mechanism_response()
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
    print('%-10s balanced accuracy %.3f (plain %.3f) on %d test samples, bar 0.80 -> %s   confusion %s'
          % (variant, r['bal_acc'], r['acc'], r['n_test'], 'PASS' if r['bal_acc'] >= 0.80 else 'FAIL', r['confusion']))
rl = loo(tab, pair, 'clean')
out['pair_loo'] = rl
print('%-10s balanced accuracy %.3f over all %d networks (declared secondary)  confusion %s'
      % ('loo', rl['bal_acc'], rl['n'], rl['confusion']))

print()
print('THREE-WAY (gain, PV, recurrent) and FOUR-WAY (plus intact), test half, clean')
for name, cls in (('three', ['gain_half', 'pv_output_hypo', 'pyr_synaptic_gain_loss']),
                  ('four', STATES)):
    r = fit_apply(tab, cls, 'clean')
    out[name + '_way'] = r
    print('  %-6s labels %s balanced accuracy %.3f on %d samples' % (name, r['labels'], r['bal_acc'], r['n_test']))
    for i, a in enumerate(r['labels']):
        print('     truth %-10s -> %s' % (a, '  '.join('%s %d' % (b, r['confusion'][i][j])
                                                       for j, b in enumerate(r['labels']))))
    rr = loo(tab, cls, 'clean')
    out[name + '_way_loo'] = rr
    print('     leave-one-out balanced accuracy %.3f over %d samples' % (rr['bal_acc'], rr['n']))

res = os.path.join(MINE, 'STIM_WATCH_READ_20261126.json')
with open(res, 'w') as f:
    json.dump(out, f, indent=1, default=float)
print()
print('written %s' % res)
