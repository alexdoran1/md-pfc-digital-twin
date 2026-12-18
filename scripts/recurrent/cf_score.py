"""Score the free-running constant whole-MD roster and the pinned mechanism readout.

Pick (Codex's frozen calibration rule, C40 ruling): per network choose among withholding, +0.25, +0.5 and
+1.0 by BALANCED ACCURACY on trials 1-128; ties go to withholding, then to the weaker dose. Score the choice
on trials 129-256, lesioned and on the matched intact copy. The -0.5 level is not in the choice and is
reported separately. Intervals: canon_verdict._b16_boot (10,000 draws, default_rng(0)), alphabetical order.
"""
import json
import os
import sys

import numpy as np

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import canon_verdict as CV  # noqa: E402

B = os.environ['PAPER1_RECURRENT_STEADY_ARCHIVE']
NETS = sorted(l.split()[0] for l in open(os.path.join(B, 'roster_cf.txt')) if l.strip())
LEV = ['m050', 'p025', 'p050', 'p100']
ORDER = ['none', 'p025', 'p050', 'p100']                  # choice set and tie order: withhold, then weaker dose
POPS = ['E', 'PV', 'SOM', 'VIP', 'MD1', 'MD2']
OWN = 0.294
CAL, HOLD = np.arange(128), np.arange(128, 256)
DELAY = slice(420, 720)


def dp(p, l):
    return float(CV.b16_sdt(p, l)[0])


def bal(p, l):
    r = l // 2
    return sum(100.0 * float((p[r == k] == l[r == k]).mean()) for k in (0, 1)) / 2


def boot(x):
    med, ci = CV._b16_boot(np.asarray(x, float))
    return med, ci[0], ci[1]


def arm(n, a, mech=False):
    p = os.path.join(B, 'out_cf_%s' % n, 'MW_%s_%s.npz' % (n, a))
    if not os.path.exists(p):
        return None
    z = np.load(p, allow_pickle=False)
    o = dict(pred=z['pred'].astype(int), lab=z['lab'].astype(int))
    if mech:
        o['cnt'] = np.asarray(z['cnt'], float)              # (trials, substeps, 6)
        o['g'] = np.asarray(z['g'], float)                  # (trials, substeps)
        o['ctx'] = np.asarray(z['instructed_modality']).astype(int)
        c = np.asarray(z['curr'], float)                    # (trials, substeps, target, source)
        o['cE'] = c[:, :, 0, :3]                            # onto E from E, PV, SOM
        o['wr'] = np.asarray(z['winrate'], float)
    return o


NCELL = np.array([819, 68, 68, 69, 128, 128], float)


def mech(o, w):
    rate = o['cnt'][:, w, :].sum(1) / (o['cnt'][:, w, :].shape[1] * 0.002) / NCELL    # Hz per cell
    g = o['g'][:, w].mean(1)
    cs = [g[o['ctx'] == k].mean() for k in np.unique(o['ctx'])]
    cur = o['cE'][:, w, :].mean((0, 1))
    pe = o['pred'] == o['lab']
    r = o['lab'] // 2
    erate = rate[:, 0]
    return dict(rate=rate.mean(0), g=float(g.mean()), gcon=float(abs(cs[0] - cs[1])) if len(cs) == 2 else float('nan'),
                cEE=float(cur[0]), cPV=float(cur[1]), cSOM=float(cur[2]),
                erule=float(abs(erate[r == 0].mean() - erate[r == 1].mean())),
                grule=float(abs(g[r == 0].mean() - g[r == 1].mean())))


rows, missing = {}, []
for n in NETS:
    A = {a: arm(n, a) for a in ['off', 'intact_off'] + LEV + ['intact_' + x for x in LEV]}
    if any(v is None for v in A.values()):
        missing.append(n)
        continue
    off, ioff = A['off'], A['intact_off']
    cb = {a: bal(A[a]['pred'][CAL], A[a]['lab'][CAL]) for a in LEV}
    cb['none'] = bal(off['pred'][CAL], off['lab'][CAL])
    best = max(cb[a] for a in ORDER)
    tie = sum(cb[a] == best for a in ORDER) > 1
    pick = [a for a in ORDER if cb[a] == best][0]

    def hd(x, y, f):
        return f(x['pred'][HOLD], x['lab'][HOLD]) - f(y['pred'][HOLD], y['lab'][HOLD])
    if pick == 'none':
        hold = holdb = ich = ichb = 0.0
    else:
        hold, holdb = hd(A[pick], off, dp), hd(A[pick], off, bal)
        ich, ichb = hd(A['intact_' + pick], ioff, dp), hd(A['intact_' + pick], ioff, bal)
    r = dict(pick=pick, tie=tie, hold=hold, holdb=holdb, ich=ich, ichb=ichb)
    for a in LEV:
        r['g_' + a] = dp(A[a]['pred'], A[a]['lab']) - dp(off['pred'], off['lab'])
        r['i_' + a] = dp(A['intact_' + a]['pred'], A['intact_' + a]['lab']) - dp(A['intact_off']['pred'], A['intact_off']['lab'])
        r['ib_' + a] = bal(A['intact_' + a]['pred'], A['intact_' + a]['lab']) - bal(A['intact_off']['pred'], A['intact_off']['lab'])
    rows[n] = r

N = [n for n in NETS if n in rows]
print('cells scored %d of %d; missing %s' % (len(N), len(NETS), missing or 'none'))
print()
print('PER NETWORK: pick, held-out gain, intact change at the pick; then each level on all trials (lesion / intact)')
for n in N:
    r = rows[n]
    print('%-7s %-5s %+0.3f  %+0.3f | ' % (n, r['pick'], r['hold'], r['ich']) +
          '  '.join('%s %+0.3f/%+0.3f' % (a, r['g_' + a], r['i_' + a]) for a in LEV))
print()
h = [rows[n]['hold'] for n in N]
ic = [rows[n]['ich'] for n in N]
m, lo, hi = boot(h)
im, ilo, ihi = boot(ic)
bm, _, _ = boot([rows[n]['holdb'] for n in N])
bml, bmlo, bmhi = boot([rows[n]['holdb'] for n in N])
print('PICKED LEVEL (held-out trials 129-256): %+0.3f d prime [%+0.3f, %+0.3f], helped %d of %d; %+0.2f balanced points [%+0.2f, %+0.2f]'
      % (m, lo, hi, sum(v > 0 for v in h), len(h), bml, bmlo, bmhi))
print('  intact median %+0.3f [%+0.3f, %+0.3f], rule >= -0.30 %s, healthy losing 5+ points %d of %d'
      % (im, ilo, ihi, 'PASS' if im >= -0.30 else 'FAIL', sum(rows[n]['ichb'] <= -5 for n in N), len(N)))
pk = [rows[n]['pick'] for n in N]
print('  picks: ' + ', '.join('%s %d' % (a, pk.count(a)) for a in ORDER) + '; ties encountered %d' % sum(rows[n]['tie'] for n in N))
print('  (the -0.5 level is outside the choice by the frozen rule and is reported on its own below)')
print('  fraction of own-fitted +%0.3f kept: %0.2f' % (OWN, m / OWN))
print()
print('EACH FIXED LEVEL ON ITS OWN, EXPLORATORY (all 256 trials, not the frozen primary)')
for a in LEV:
    g = [rows[n]['g_' + a] for n in N]
    i = [rows[n]['i_' + a] for n in N]
    gm, gl, gh = boot(g)
    imm, il, ih = boot(i)
    print('  %-5s lesion %+0.3f [%+0.3f, %+0.3f] helped %2d/%d | intact %+0.3f [%+0.3f, %+0.3f] losing 5+ %2d/%d'
          % (a, gm, gl, gh, sum(v > 0 for v in g), len(g), imm, il, ih, sum(rows[n]['ib_' + a] <= -5 for n in N), len(N)))

print()
print('MECHANISM READOUT, lesioned networks, change against the untreated arm of the same cell (median over networks)')
MR = {}
for n in N:
    off = arm(n, 'off', True)
    MR[n] = {}
    for a in ['p100', 'p050', 'm050']:
        t = arm(n, a, True)
        for wn, w in (('whole', slice(0, 820)), ('delay', DELAY)):
            mo, mt = mech(off, w), mech(t, w)
            MR[n][(a, wn)] = dict(
                rate=(100 * (mt['rate'] / mo['rate'] - 1)).tolist(),
                g=mt['g'] - mo['g'], gcon=mt['gcon'] - mo['gcon'], gcon0=mo['gcon'],
                cEE=mt['cEE'] - mo['cEE'], cPV=mt['cPV'] - mo['cPV'], cSOM=mt['cSOM'] - mo['cSOM'],
                cEE0=mo['cEE'], cPV0=mo['cPV'], erule=mt['erule'] - mo['erule'], grule=mt['grule'] - mo['grule'])
for a in ['p100', 'p050', 'm050']:
    for wn in ('whole', 'delay'):
        L = [MR[n][(a, wn)] for n in N]
        rt = np.median(np.array([x['rate'] for x in L]), 0)
        def md(k):
            return float(np.median([x[k] for x in L]))
        print('  %-5s %-5s rates %% E %+5.1f PV %+5.1f SOM %+5.1f VIP %+5.1f MD1 %+5.1f MD2 %+5.1f | gain %+0.4f, '
              'context contrast %+0.4f (untreated %0.4f; fell in %d/%d) | onto E: from E %+0.4f, from PV %+0.4f, from SOM %+0.4f '
              '(untreated E %+0.4f, PV %+0.4f) | rule separation: E rate %+0.3f Hz, gain %+0.4f'
              % (a, wn, *rt, md('g'), md('gcon'), md('gcon0'), sum(x['gcon'] < 0 for x in L), len(L),
                 md('cEE'), md('cPV'), md('cSOM'), md('cEE0'), md('cPV0'), md('erule'), md('grule')))
json.dump({'rows': rows, 'mech': {n: {'%s|%s' % k: v for k, v in d.items()} for n, d in MR.items()}},
          open(os.environ['PAPER1_SCORE_OUT'], 'x'), indent=1, default=float)
print('written CF_SCORE.json')
