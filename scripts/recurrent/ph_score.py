"""Score the PV-to-pyramidal hold on the 16 C31 networks under CODEX_PLAN_PAPER1_SAME_ARM_PATHWAY_HOLDS_20261125."""
import hashlib
import json
import os
import re
import sys

import numpy as np

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import canon_verdict as CV  # noqa: E402

P = os.environ['PAPER1_RECURRENT_HOLD_ARCHIVE']
S = os.environ['PAPER1_RECURRENT_ARCHIVE']
NETS = ['s1001', 's1010', 's1011', 's1012', 's1013', 's1014', 's1015', 's1016', 's1017', 's1018', 's1019', 's1020',
        's1021', 's1022', 's1023', 's404']          # original C31 roster order
NCELL = np.array([819, 68, 68, 69, 128, 128], float)


def ld(p):
    z = np.load(p, allow_pickle=False)
    pred, lab = z['pred'].astype(int), z['lab'].astype(int)
    r = lab // 2
    acc = [100.0 * float((pred[r == k] == lab[r == k]).mean()) for k in (0, 1)]
    c = z['cnt'].astype(float)
    return dict(d=float(CV.b16_sdt(pred, lab)[0]), acc=acc, bal=sum(acc) / 2,
                rate=(c.sum(1) / (c.shape[1] * 0.002) / NCELL).mean(0),
                sha=hashlib.sha256(pred.astype(np.int8).tobytes()).hexdigest()[:16],
                lsha=hashlib.sha256(lab.astype(np.int8).tobytes()).hexdigest()[:16])


rows, bad = [], []
for n in NETS:
    st = 'pk' if os.path.isdir(os.path.join(P, 'out_pk_%s' % n)) else 'ph'
    d = os.path.join(P, 'out_%s_%s' % (st, n))
    F, U, Bh = (ld(os.path.join(d, 'MW_%s_%s.npz' % (n, a))) for a in ('off', 'md1const', 'hold'))
    RF, RU = (ld(os.path.join(S, 'out_mc_%s' % n, 'MW_%s_%s.npz' % (n, a))) for a in ('off', 'md1const'))
    log = open(os.path.join(P, 'logs', '%s_%s.log' % (st, n))).read()
    m = re.search(r'\[ROUTE\] hold done mode play mean\|delta\| (\S+) max\|delta\| (\S+) n (\d+)', log)
    pv = re.search(r'\[ROUTE\] hold PV fast source vs recurrence term max\|diff\| (\S+)', log)
    ident = F['sha'] == RF['sha'] and U['sha'] == RU['sha'] and F['lsha'] == RF['lsha']
    if not ident:
        bad.append(n)
    rows.append(dict(net=n, stage=st, ident=ident, F=F, U=U, B=Bh, route=m.groups() if m else None,
                     uf=U['d'] - F['d'], ub=U['d'] - Bh['d'], bf=Bh['d'] - F['d'],
                     half=(U['d'] - Bh['d']) - 0.5 * (U['d'] - F['d'])))

print('identity (F and U reproduce the archived C31 arms): %d of %d%s' % (16 - len(bad), 16, (' FAILED: %s' % bad) if bad else ''))
if bad:
    print('*** identity failed; not scored ***')
    sys.exit(1)
print()
print('net     U-F     U-B     B-F   (U-B)-0.5(U-F) | look% F/U/B          listen% F/U/B        | hold mean|d| max|d|')
for r in rows:
    print('%-6s %+6.3f  %+6.3f  %+6.3f  %+6.3f        | %5.1f %5.1f %5.1f    %5.1f %5.1f %5.1f   | %s %s'
          % (r['net'], r['uf'], r['ub'], r['bf'], r['half'], r['F']['acc'][0], r['U']['acc'][0], r['B']['acc'][0],
             r['F']['acc'][1], r['U']['acc'][1], r['B']['acc'][1], r['route'][0], r['route'][1]))
print()
for k, nm in (('uf', 'U-F (reference, +0.462 recorded)'), ('ub', 'U-B (pathway contribution)'),
              ('half', '(U-B)-0.5(U-F) (half-benefit contrast)'), ('bf', 'B-F (benefit left under the hold)')):
    v = [r[k] for r in rows]
    med, ci = CV._b16_boot(np.asarray(v, float))
    print('%-40s median %+0.3f d prime [%+0.3f, %+0.3f], positive in %d of 16%s'
          % (nm, med, ci[0], ci[1], sum(x > 0 for x in v), '  -> lower limit above zero' if ci[0] > 0 else ''))
for k, nm in (('bal', 'balanced accuracy, points'),):
    for a, b, lab in (('U', 'F', 'U-F'), ('U', 'B', 'U-B'), ('B', 'F', 'B-F')):
        v = [r[a][k] - r[b][k] for r in rows]
        med, ci = CV._b16_boot(np.asarray(v, float))
        print('%-40s median %+0.2f [%+0.2f, %+0.2f]' % ('%s %s' % (nm, lab), med, ci[0], ci[1]))
for i, nm in enumerate(('look (visual rule) %', 'listen (auditory rule) %')):
    print('%-28s median F %0.1f  U %0.1f  B %0.1f' % (nm, *[float(np.median([r[a]['acc'][i] for r in rows])) for a in 'FUB']))
print()
print('rates, delay window, Hz, median over 16 (E PV SOM VIP MD1 MD2)')
for a in 'FUB':
    print('  %s  %s' % (a, ' '.join('%6.2f' % x for x in np.median(np.array([r[a]['rate'] for r in rows]), 0))))
mx = max(float(r['route'][1]) for r in rows)
print('largest replaced difference on the PV source, any network: %0.4f; route values per arm = %s' % (mx, rows[0]['route'][2]))
json.dump([{k: (v if not isinstance(v, dict) else {kk: (vv.tolist() if hasattr(vv, 'tolist') else vv) for kk, vv in v.items()})
            for k, v in r.items()} for r in rows], open(os.environ['PAPER1_SCORE_OUT'], 'x'), indent=1, default=str)
print('written PH_SCORE.json')
