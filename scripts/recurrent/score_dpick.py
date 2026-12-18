"""Per-network dose pick on the recurrent-loss MD1 ladder.

Rule frozen in CLAUDE_RECURRENT_MD1_DOSE_PICK_PINS_20261126 before any outcome was read:
choose among withholding, quarter, half and full on the FIRST 128 trials by balanced accuracy
(ties to withholding, then the weaker dose); score on the OTHER 128 trials.

Saved arrays only. No simulation. Canonical d-prime from canon_verdict.b16_sdt, the same
function the ladder used. Four checks run before any outcome is printed.
"""
import hashlib
import json
import os
import sys

import numpy as np

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import canon_verdict as CV  # noqa: E402

B = os.environ['PAPER1_RECURRENT_ARCHIVE']
NETS = ['s1001', 's1010', 's1011', 's1012', 's1013', 's1014', 's1015', 's1016',
        's1017', 's1018', 's1019', 's1020', 's1021', 's1022', 's1023', 's404']
FIT_RAISED = ['s1011', 's1018', 's1019', 's404']
SUBSET = [n for n in NETS if n not in FIT_RAISED]
# menu, weakest first; ties resolve in this order so withholding wins first
MENU = ['W', 'Q', 'H', 'F']
ARMLAB = {'W': 'off', 'Q': 'md1q', 'H': 'md1h', 'F': 'md1const'}
FOLDER = {'W': 'out_dq', 'Q': 'out_dq', 'H': 'out_dq', 'F': 'out_mc'}
PUBLISHED = {'Q': (0.078, 0.000), 'H': (0.181, -0.040), 'F': (0.462, -0.261)}
NH = 128  # choice half


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def load(net, code, intact=False):
    lab = ('intact_' if intact else '') + ARMLAB[code]
    p = os.path.join(B, '%s_%s' % (FOLDER[code], net), 'MW_%s_%s.npz' % (net, lab))
    if not os.path.exists(p):
        return None
    with np.load(p, allow_pickle=False) as z:
        return {'pred': z['pred'].astype(int), 'lab': z['lab'].astype(int),
                'cue': np.asarray(z['cue'], dtype=np.float64),
                'instr': z['instructed_modality'].astype(int)}


def dprime(o, idx):
    dp, _ = CV.b16_sdt(o['pred'][idx], o['lab'][idx])
    return float(dp)


def balacc(o, idx):
    p, l = o['pred'][idx], o['lab'][idx]
    r = l // 2
    vals = []
    for k in (0, 1):
        m = (r == k)
        if m.sum() == 0:
            return float('nan')
        vals.append(100.0 * float((p[m] == l[m]).mean()))
    return sum(vals) / 2.0


def boot(x, n=10000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    m = np.median(x[idx], axis=1)
    return float(np.median(x)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


A = {}
for net in NETS:
    for code in MENU:
        for it in (False, True):
            A[(net, code, it)] = load(net, code, it)

print('=' * 112)
print('CHECKS, all four on saved data, before any outcome is printed')
print('=' * 112)
fail = []

# (1) trial identity across folders, lesioned and intact
bad = []
for net in NETS:
    for it in (False, True):
        ref = A[(net, 'W', it)]
        if ref is None:
            bad.append('%s %s missing withholding' % (net, 'intact' if it else 'lesioned'))
            continue
        key = (sha(ref['lab']), sha(ref['cue']), sha(ref['instr']))
        for code in MENU:
            o = A[(net, code, it)]
            if o is None:
                bad.append('%s %s %s MISSING ARM' % (net, 'intact' if it else 'lesioned', code))
                continue
            if (sha(o['lab']), sha(o['cue']), sha(o['instr'])) != key:
                bad.append('%s %s %s trials differ' % (net, 'intact' if it else 'lesioned', code))
print('(1) trial identity across out_dq and out_mc, 4 arms x 2 states x 16 nets: %s%s'
      % ('PASS, 128 of 128 arms on one trial set' if not bad else 'FAIL', '' if not bad else ' ' + '; '.join(bad[:6])))
if bad:
    fail.append('trial identity')

# (2) the untreated arm was simulated twice, once per folder; choices must be identical
bad2 = []
for net in NETS:
    for it in (False, True):
        lab = ('intact_' if it else '') + 'off'
        ps = []
        for fo in ('out_dq', 'out_mc'):
            p = os.path.join(B, '%s_%s' % (fo, net), 'MW_%s_%s.npz' % (net, lab))
            if not os.path.exists(p):
                bad2.append('%s %s %s missing' % (net, lab, fo))
                continue
            with np.load(p, allow_pickle=False) as z:
                ps.append(sha(z['pred'].astype(int)))
        if len(ps) == 2 and ps[0] != ps[1]:
            bad2.append('%s %s choices differ' % (net, lab))
print('(2) untreated arm reproduces itself across the two runs, 32 of 32 arms: %s%s'
      % ('PASS' if not bad2 else 'FAIL', '' if not bad2 else ' ' + '; '.join(bad2[:6])))
if bad2:
    fail.append('untreated reproduction')

# (3) whole-set reproduction of the published ladder medians
ALL = np.arange(256)
repro = {}
for code in ('Q', 'H', 'F'):
    g = [dprime(A[(n, code, False)], ALL) - dprime(A[(n, 'W', False)], ALL) for n in NETS]
    i = [dprime(A[(n, code, True)], ALL) - dprime(A[(n, 'W', True)], ALL) for n in NETS]
    repro[code] = (float(np.median(g)), float(np.median(i)))
ok3 = True
for code in ('Q', 'H', 'F'):
    pg, pi = PUBLISHED[code]
    mg, mi = repro[code]
    good = (abs(mg - pg) <= 0.0015) and (abs(mi - pi) <= 0.0015)
    ok3 = ok3 and good
    print('    %s whole 256: gain %+0.3f (published %+0.3f), intact %+0.3f (published %+0.3f) %s'
          % (code, mg, pg, mi, pi, 'match' if good else 'DIFFER'))
print('(3) whole-set reproduction of the published ladder: %s' % ('PASS' if ok3 else 'FAIL'))
if not ok3:
    fail.append('ladder reproduction')

# (4) halves
CH, EV = np.arange(0, NH), np.arange(NH, 256)
ok4 = (len(CH) == 128 and len(EV) == 128 and len(set(CH.tolist()) & set(EV.tolist())) == 0)
print('(4) halves disjoint, %d choice trials and %d scoring trials, overlap %d: %s'
      % (len(CH), len(EV), len(set(CH.tolist()) & set(EV.tolist())), 'PASS' if ok4 else 'FAIL'))
if not ok4:
    fail.append('halves')

print()
if fail:
    print('CHECKS FAILED: %s -- nothing scored.' % ', '.join(fail))
    sys.exit(2)
print('ALL FOUR CHECKS PASS. Scoring once.')
print()

print('=' * 112)
print('PER NETWORK. choice on trials 1-128 by balanced accuracy, ties to withholding then the weaker dose')
print('=' * 112)
print('net      ba_W    ba_Q    ba_H    ba_F   pick   eval d_gain  eval bal_gain  intact d_chg  intact bal_chg')
rows = []
for net in NETS:
    ba = {c: balacc(A[(net, c, False)], CH) for c in MENU}
    best = max(ba.values())
    pick = next(c for c in MENU if ba[c] == best)
    dW = dprime(A[(net, 'W', False)], EV)
    bW = balacc(A[(net, 'W', False)], EV)
    idW = dprime(A[(net, 'W', True)], EV)
    ibW = balacc(A[(net, 'W', True)], EV)
    dP = dprime(A[(net, pick, False)], EV)
    bP = balacc(A[(net, pick, False)], EV)
    idP = dprime(A[(net, pick, True)], EV)
    ibP = balacc(A[(net, pick, True)], EV)
    r = dict(net=net, pick=pick, ba_choice={c: ba[c] for c in MENU},
             gain=dP - dW, bal=bP - bW, ichg=idP - idW, ibal=ibP - ibW,
             fit='raised' if net in FIT_RAISED else 'lowered')
    for c in ('Q', 'H', 'F'):
        r['fixed_gain_' + c] = dprime(A[(net, c, False)], EV) - dW
        r['fixed_bal_' + c] = balacc(A[(net, c, False)], EV) - bW
        r['fixed_ichg_' + c] = dprime(A[(net, c, True)], EV) - idW
        r['fixed_ibal_' + c] = balacc(A[(net, c, True)], EV) - ibW
    rows.append(r)
    print('%-8s %6.2f %7.2f %7.2f %7.2f   %-4s %+10.3f %+14.2f %+13.3f %+15.2f'
          % (net, ba['W'], ba['Q'], ba['H'], ba['F'], pick, r['gain'], r['bal'], r['ichg'], r['ibal']))

print()
print('=' * 112)
print('RESULT, evaluation half only (trials 129-256)')
print('=' * 112)


def line(tag, gains, ichg, ibal, bals):
    med, lo, hi = boot(gains)
    im, il, ih = boot(ichg)
    bm, _, _ = boot(bals)
    l5 = sum(1 for v in ibal if v <= -5.0)
    print('%-26s gain %+0.3f [%+0.3f, %+0.3f]  helped %2d/%2d  %+6.2f bal pts | intact %+0.3f [%+0.3f, %+0.3f]  losing 5+: %2d/%2d'
          % (tag, med, lo, hi, sum(1 for v in gains if v > 0), len(gains), bm, im, il, ih, l5, len(ibal)))
    return dict(gain=med, lo=lo, hi=hi, helped=sum(1 for v in gains if v > 0), bal=bm,
                intact=im, ilo=il, ihi=ih, lost5=l5, n=len(gains))


out = {}
for tag, sel in (('PRIMARY, all 16', NETS), ('SECONDARY, the 12 lowered', SUBSET)):
    print()
    print(tag)
    rs = [r for r in rows if r['net'] in sel]
    out[tag] = {}
    out[tag]['pick'] = line('  per-network pick', [r['gain'] for r in rs], [r['ichg'] for r in rs],
                            [r['ibal'] for r in rs], [r['bal'] for r in rs])
    for c in ('Q', 'H', 'F'):
        out[tag]['fixed_' + c] = line('  fixed %s' % {'Q': 'quarter', 'H': 'half', 'F': 'full'}[c],
                                      [r['fixed_gain_' + c] for r in rs], [r['fixed_ichg_' + c] for r in rs],
                                      [r['fixed_ibal_' + c] for r in rs], [r['fixed_bal_' + c] for r in rs])
    cnt = {c: sum(1 for r in rs if r['pick'] == c) for c in MENU}
    print('  picks: withholding %d, quarter %d, half %d, full %d  (of %d)'
          % (cnt['W'], cnt['Q'], cnt['H'], cnt['F'], len(rs)))
    out[tag]['counts'] = cnt
    pm = [r['gain'] - r['fixed_gain_F'] for r in rs]
    m, lo, hi = boot(pm)
    print('  pick minus fixed full      %+0.3f [%+0.3f, %+0.3f], better in %d of %d'
          % (m, lo, hi, sum(1 for v in pm if v > 0), len(pm)))
    out[tag]['pick_minus_full'] = dict(med=m, lo=lo, hi=hi, better=sum(1 for v in pm if v > 0))
    pq = [r['gain'] - r['fixed_gain_Q'] for r in rs]
    m, lo, hi = boot(pq)
    print('  pick minus fixed quarter   %+0.3f [%+0.3f, %+0.3f], better in %d of %d'
          % (m, lo, hi, sum(1 for v in pq if v > 0), len(pq)))
    out[tag]['pick_minus_quarter'] = dict(med=m, lo=lo, hi=hi, better=sum(1 for v in pq if v > 0))

res = os.environ['PAPER1_SCORE_OUT']
with open(res, 'x') as f:
    json.dump({'rule': 'choice on trials 1-128 by balanced accuracy, ties to withholding then weaker dose; '
                       'scored on trials 129-256', 'checks_passed': True, 'reproduction': repro,
               'rows': rows, 'summary': out, 'nets': NETS, 'fit_raised': FIT_RAISED}, f, indent=1, default=float)
print()
print('written %s' % res)
