#!/usr/bin/env python
"""pq_dosepick.py OUTJSON : per-network dose pick on the clock-free MD conductance arms, by CLAUDE_TRN_CLOCKFREE_DOSE_PICK_PINS_20261125.
Saved arrays only, no simulation, no GPU. For each of the 18 PV-admitted networks: choose among withholding and that network's four
calibrated conductance doses using balanced accuracy on the FIRST 128 of its 256 trials, then score the frozen choice on the SECOND 128
against no current on those same trials, lesioned and intact. Ties go to withholding, then to the smallest dose (pinned, mine, conservative).
Reference current arms are excluded from the choice and reported beside it. d prime from canon_verdict.b16_sdt; intervals from
canon_verdict._b16_boot (10,000 draws, default_rng(0), alphabetical network order)."""
import sys, os, json, hashlib, glob, re
from pathlib import Path

import numpy as np

R = os.environ["PAPER1_PV_ARCHIVE"]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # canonical canon_verdict 6061cda5, copied from workpc so every number matches the rest of the day
import canon_verdict as CV
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
NETS = sorted([d.split('_')[0] for d in os.listdir(R + '/eval') if d.endswith('_healthy')])
expected = json.loads((Path(__file__).resolve().parents[2] /
                       "data/archived/pv_calibration/PQ_PICK_20261125.json").read_text())
pilot = sys.argv[1:] == ["--pilot"]
assert NETS == (["s1001"] if pilot else expected["networks"]), NETS
HALF = 128


def arms(net, state):
    d = os.path.join(R, 'eval', '%s_%s' % (net, state))
    out = {}
    for p in sorted(glob.glob(d + '/MW_%s_*.npz' % net)):
        lab = re.match(r'MW_%s_(.+)\.npz$' % net, os.path.basename(p)).group(1)
        with np.load(p, allow_pickle=False) as z:
            m = json.loads(str(z['meta']))
            out[lab] = {'pred': z['pred'].astype(int), 'lab': z['lab'].astype(int), 'md_hz': m.get('md_hz'), 'seed0': m.get('seed0'), 'n': int(z['pred'].size), 'sha256': sha(p)}
    return out


def bal(pred, lab, sl):
    p, l = pred[sl], lab[sl]
    return float(np.mean([100.0 * float((p[l // 2 == k] == l[l // 2 == k]).mean()) for k in (0, 1)]))


def dprime(pred, lab, sl):
    d, _ = CV.b16_sdt(pred[sl], lab[sl]); return float(d)


def boot(v):
    med, ci = CV._b16_boot(np.asarray(v, float))
    return {'median': float(med), 'interval': [float(x) for x in ci], 'n_pos': int((np.asarray(v, float) > 0).sum()), 'n': len(v)}


A, B = slice(0, HALF), slice(HALF, 2 * HALF)
per = {}; ties = 0
for n in NETS:
    L = arms(n, 'pv_output_hypo'); I = arms(n, 'healthy')
    doses = sorted([k for k in L if k.startswith('G')], key=lambda k: float(k[1:].replace('p', '.')))
    assert 'W' in L and len(doses) == 4, (n, list(L))
    assert all(L[k]['n'] == 2 * HALF for k in L) and all(np.array_equal(L[k]['lab'], L['W']['lab']) for k in L)
    assert np.array_equal(L['Z']['pred'], L['W']['pred']), 'dose 0 must reproduce withholding: ' + n
    options = ['W'] + doses
    first = {k: bal(L[k]['pred'], L[k]['lab'], A) for k in options}
    best = max(first.values())
    tied = [k for k in options if first[k] == best]
    pick = 'W' if 'W' in tied else tied[0]          # pinned tie rule: withholding, then smallest dose
    if len(tied) > 1: ties += 1
    e = {'options': options, 'first_half_balanced': first, 'tied': tied, 'n_tied': len(tied), 'pick': pick,
         'pick_dose': (0.0 if pick == 'W' else float(pick[1:].replace('p', '.'))), 'md_hz_pick': L[pick]['md_hz'], 'md_hz_withhold': L['W']['md_hz']}
    e['md_hz_pct_change'] = 100.0 * (L[pick]['md_hz'] / L['W']['md_hz'] - 1.0)
    e['lesion'] = {'bal_change': bal(L[pick]['pred'], L[pick]['lab'], B) - bal(L['W']['pred'], L['W']['lab'], B),
                   'd_change': dprime(L[pick]['pred'], L[pick]['lab'], B) - dprime(L['W']['pred'], L['W']['lab'], B),
                   'bal_withhold': bal(L['W']['pred'], L['W']['lab'], B), 'd_withhold': dprime(L['W']['pred'], L['W']['lab'], B)}
    e['intact'] = {'bal_change': bal(I[pick]['pred'], I[pick]['lab'], B) - bal(I['W']['pred'], I['W']['lab'], B),
                   'd_change': dprime(I[pick]['pred'], I[pick]['lab'], B) - dprime(I['W']['pred'], I['W']['lab'], B)}
    # doses are calibrated per network, so the fixed arms are keyed by their MULTIPLE (rank among the four), never by the label
    for key, fx in list(zip(['x0.5', 'x1', 'x2', 'x3'], doses)) + [(k, k) for k in ('REF_filtconst', 'REFU') if k in L]:
        e.setdefault('fixed_second_half', {})[key] = {'label': fx, 'bal': bal(L[fx]['pred'], L[fx]['lab'], B) - e['lesion']['bal_withhold'],
                                                      'd': dprime(L[fx]['pred'], L[fx]['lab'], B) - e['lesion']['d_withhold'],
                                                      'intact_d': dprime(I[fx]['pred'], I[fx]['lab'], B) - dprime(I['W']['pred'], I['W']['lab'], B)}
    e['pick_multiple'] = 'withhold' if pick == 'W' else ['x0.5', 'x1', 'x2', 'x3'][doses.index(pick)]
    per[n] = e
out = {'pins': 'CLAUDE_TRN_CLOCKFREE_DOSE_PICK_PINS_20261125', 'networks': NETS, 'n': len(NETS), 'split': [HALF, HALF],
       'scorer_sha256': sha(CV.__file__), 'bootstrap': 'canon_verdict._b16_boot: %d draws, default_rng(0), alphabetical order' % CV.B16_NBOOT,
       'tie_rule': 'withholding first, then the smallest dose (pinned, conservative)', 'n_networks_with_a_tie': ties, 'per_network': per}
out['picked'] = {n: per[n]['pick_multiple'] for n in NETS}
out['picked_label_and_dose'] = {n: {'label': per[n]['pick'], 'dose': per[n]['pick_dose']} for n in NETS}
out['pick_counts'] = {k: sum(1 for n in NETS if per[n]['pick_multiple'] == k) for k in ('withhold', 'x0.5', 'x1', 'x2', 'x3')}
out['n_withheld'] = sum(1 for n in NETS if per[n]['pick'] == 'W')
out['pick_result'] = {'lesion_bal': boot([per[n]['lesion']['bal_change'] for n in NETS]), 'lesion_d': boot([per[n]['lesion']['d_change'] for n in NETS]),
                      'intact_bal': boot([per[n]['intact']['bal_change'] for n in NETS]), 'intact_d': boot([per[n]['intact']['d_change'] for n in NETS]),
                      'intact_losing_5_points': [n for n in NETS if per[n]['intact']['bal_change'] <= -5.0],
                      'md_hz_pct_change_median': float(np.median([per[n]['md_hz_pct_change'] for n in NETS]))}
fx_keys = sorted({k for n in NETS for k in per[n].get('fixed_second_half', {})})
out['fixed_dose_second_half'] = {k: {'lesion_d': boot([per[n]['fixed_second_half'][k]['d'] for n in NETS if k in per[n].get('fixed_second_half', {})]),
                                     'lesion_bal': boot([per[n]['fixed_second_half'][k]['bal'] for n in NETS if k in per[n].get('fixed_second_half', {})]),
                                     'intact_d': boot([per[n]['fixed_second_half'][k]['intact_d'] for n in NETS if k in per[n].get('fixed_second_half', {})])} for k in fx_keys}
best_fixed = max((v['lesion_d']['median'], k) for k, v in out['fixed_dose_second_half'].items() if k.startswith('x'))
out['comparison'] = {'best_fixed_dose_on_second_half': best_fixed[1], 'its_lesion_d': best_fixed[0],
                     'pick_minus_best_fixed_d': boot([per[n]['lesion']['d_change'] - per[n]['fixed_second_half'][best_fixed[1]]['d'] for n in NETS]),
                     'pick_beats_best_fixed': None}
c = out['comparison']['pick_minus_best_fixed_d']
out['comparison']['pick_beats_best_fixed'] = bool(c['interval'][0] > 0)
if pilot:
    assert per["s1001"] == expected["per_network"]["s1001"]
    out = {"network": "s1001", "selected_dose": per["s1001"]["pick"], "per_network_scores_and_hashes_identical": True}
print(json.dumps(out, indent=1, default=lambda o: None))
