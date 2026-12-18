"""Score the constant negative MD1 arm against the bars pinned in CLAUDE_RECURRENT_MD1_CONSTANT_PINS_20261125.

Canonical d-prime from canon_verdict.b16_sdt, the same function the benchmark run used.
Identity gate: the untreated arms must reproduce the benchmark run's untreated arms on the same fresh trials.
Scored once. No network dropped.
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
REF = json.load(open(Path(__file__).resolve().parents[2] / 'data/archived/recurrent/sepctl_untreated_ref.json'))
NETS = ['s1001', 's1010', 's1011', 's1012', 's1013', 's1014', 's1015', 's1016',
        's1017', 's1018', 's1019', 's1020', 's1021', 's1022', 's1023', 's404']
# pre-declared in the pins, BEFORE any outcome: the fit raised MD1 in these four, so a constant
# negative command opposes the fit there. The 12-network subset is the pre-declared secondary.
FIT_RAISED = ['s1011', 's1018', 's1019', 's404']
SUBSET = [n for n in NETS if n not in FIT_RAISED]
PAIR_BENCH, PAIR_INTACT = 0.862, -0.740
import sys as _s
DOSE = _s.argv[1] if len(_s.argv) > 1 else 'md1q'
PN = ['E', 'PV', 'SOM', 'VIP', 'MD1', 'MD2']


def arm(net, label):
    p = os.path.join(B, 'out_dq_%s' % net, 'MW_%s_%s.npz' % (net, label))
    if not os.path.exists(p):
        return None
    with np.load(p, allow_pickle=False) as z:
        o = {'pred': z['pred'].astype(int), 'lab': z['lab'].astype(int)}
        if 'winrate' in z.files:
            o['winrate'] = np.asarray(z['winrate'], dtype=np.float64)
    dp, _ = CV.b16_sdt(o['pred'], o['lab'])
    r = o['lab'] // 2
    pc = [100.0 * float((o['pred'][r == k] == o['lab'][r == k]).mean()) for k in (0, 1)]
    o['d'] = float(dp)
    o['balanced'] = sum(pc) / 2.0
    o['pred_sha'] = hashlib.sha256(o['pred'].tobytes()).hexdigest()[:16]
    return o


def boot(x, n=10000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    m = np.median(x[idx], axis=1)
    return float(np.median(x)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


print('=' * 108)
print('IDENTITY GATE: untreated arms must reproduce the benchmark run on the same fresh trials (seed 97661000)')
print('=' * 108)
gate_ok = True
for net in NETS:
    row = []
    for a in ('off', 'intact_off'):
        mine, ref = arm(net, a), (REF.get(net) or {}).get(a)
        if mine is None or ref is None:
            row.append('%s MISSING' % a)
            gate_ok = False
            continue
        same = (mine['pred_sha'] == ref['pred_sha'])
        gate_ok = gate_ok and same
        row.append('%s %s (mine d %.3f, ref d %.3f)' % (a, 'MATCH' if same else 'DIFFER', mine['d'], ref['d']))
    print('%-8s %s' % (net, ' | '.join(row)))
print()
print('GATE: %s' % ('PASS' if gate_ok else 'FAIL'))
print()

print('=' * 108)
print('PER NETWORK. dose arm %s' % DOSE)
print('=' * 108)
print('net      fit_MD1  d_off  d_treat   gain    bal_gain   intact_chg  bal_int   MD1_off MD1_tr  MD2_off MD2_tr')
rows = []
for net in NETS:
    o = arm(net, 'off'); io_ = arm(net, 'intact_off')
    t = arm(net, DOSE); it = arm(net, 'intact_' + DOSE)
    if None in (o, t, io_, it):
        print('%-8s MISSING ARM' % net)
        continue
    m1o = m1t = m2o = m2t = float('nan')
    if 'winrate' in o and 'winrate' in t:
        wo, wt = o['winrate'].mean(0), t['winrate'].mean(0)
        m1o, m1t, m2o, m2t = wo[1, 4], wt[1, 4], wo[1, 5], wt[1, 5]
    rows.append(dict(net=net, gain=t['d'] - o['d'], bal=t['balanced'] - o['balanced'],
                     ichg=it['d'] - io_['d'], ibal=it['balanced'] - io_['balanced'],
                     m1o=m1o, m1t=m1t, m2o=m2o, m2t=m2t))
    print('%-8s %-8s %6.3f %7.3f %+7.3f %+9.2f %+11.3f %+8.2f %7.2f %6.2f %7.2f %6.2f' % (
        net, 'raised' if net in FIT_RAISED else 'LOWERED', o['d'], t['d'], t['d'] - o['d'],
        t['balanced'] - o['balanced'], it['d'] - io_['d'], it['balanced'] - io_['balanced'],
        m1o, m1t, m2o, m2t))

print()
print('=' * 108)
print('BARS')
print('=' * 108)


def report(tag, rs):
    if not rs:
        print('%s: no rows' % tag)
        return
    g = [r['gain'] for r in rs]
    ic = [r['ichg'] for r in rs]
    med, lo, hi = boot(g)
    imed, ilo, ihi = boot(ic)
    bmed, _, _ = boot([r['bal'] for r in rs])
    d1 = float(np.median([100 * (r['m1t'] - r['m1o']) / r['m1o'] for r in rs]))
    d2 = float(np.median([100 * (r['m2t'] - r['m2o']) / r['m2o'] for r in rs]))
    print()
    print('%s  n = %d' % (tag, len(rs)))
    print('  bar 1 benefit      median %+0.3f d-prime [%+0.3f, %+0.3f], helped %d of %d, %+0.2f balanced points -> %s'
          % (med, lo, hi, sum(1 for v in g if v > 0), len(g), bmed, 'PASS' if lo > 0 else 'FAIL'))
    print('  bar 2 half of pair median %+0.3f against the required %+0.3f (half of the pair %+0.3f) -> %s'
          % (med, PAIR_BENCH / 2, PAIR_BENCH, 'PASS' if med >= PAIR_BENCH / 2 else 'FAIL'))
    lost5 = sum(1 for r in rs if r['ibal'] <= -5.0)
    print('  bar 3 intact cost  median %+0.3f d-prime [%+0.3f, %+0.3f] (width %0.3f) against the pair %+0.3f; project rule (>= -0.30) %s'
          % (imed, ilo, ihi, ihi - ilo, PAIR_INTACT, 'PASS' if imed >= -0.30 else 'FAIL'))
    print('  bar 3 SAFETY       healthy networks losing 5 or more balanced points: %d of %d   (median intact balanced change %+0.2f)'
          % (lost5, len(rs), float(np.median([r['ibal'] for r in rs]))))
    print('                     interval includes zero: %s -- reported as power, NOT as evidence of no cost'
          % ('yes' if (ilo < 0 < ihi) else 'no'))
    print('  bar 4 direction    median MD1 %+0.1f %%, MD2 %+0.1f %% against untreated' % (d1, d2))


report('PRIMARY, all 16 networks', rows)
report('PRE-DECLARED SECONDARY, the 12 where the fit also lowered MD1', [r for r in rows if r['net'] in SUBSET])
print()
with open(os.environ['PAPER1_SCORE_OUT'], 'x') as f:
    json.dump({'gate_ok': gate_ok, 'rows': rows, 'fit_raised': FIT_RAISED, 'dose': DOSE}, f, indent=1, default=float)
print('written %s' % os.environ['PAPER1_SCORE_OUT'])
