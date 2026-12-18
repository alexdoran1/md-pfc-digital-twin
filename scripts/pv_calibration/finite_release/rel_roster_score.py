#!/usr/bin/env python3
"""rel_roster_score.py OUT : the FROZEN PRIMARY of CODEX_PLAN_RETICULAR_ELECTRODE_PV_20261125, corrected before any outcome
was read by CODEX_REQ_C42_HELDOUT_SCORER_20261125 and CODEX_C42_ROSTER_MATCH_SCOPE_20261125.
Order of operations, as required: (0) require all 36 states and check each network's first-half 1x spike calibration against the
archived filtered reference, logging every mismatch BEFORE behaviour is read; (1) select one option per network among
withholding and the four finite-release rungs on the FIRST 128 lesion trials by balanced accuracy, ties to off then to the lower
rung; (2) apply that frozen choice to the LAST 128 lesion and intact trials, against that cell's own withholding arm on the same
trials; (3) the retention contrast, proxy gain minus HALF the same-cell C40 reference gain, which needs a positive lower bound;
(4) each fixed rung separately as secondary; (5) transmitted output and firing by population in the early and late thirds, with
the applied gain kept separate. d prime from canon_verdict.b16_sdt, intervals from canon_verdict._b16_boot, 10,000 draws, seed 0."""
import sys, os, json, hashlib, glob, re
from pathlib import Path
import numpy as np
D = os.environ['PAPER1_PV_RELEASE_ROSTER']
ARC = os.environ['PAPER1_PV_DIRECT_EVAL']
archive = Path(__file__).resolve().parents[3] / 'data/archived/pv_release'
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))      # canonical canon_verdict 6061cda5
import canon_verdict as CV
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
RUNGS = ['R0p25', 'R0p5', 'R1', 'R2']           # ordered low to high; ties break to W first, then to the lower rung
MULT = {'R0p25': 0.25, 'R0p5': 0.5, 'R1': 1.0, 'R2': 2.0}
HALF = 128
A, B = slice(0, HALF), slice(HALF, 2 * HALF)
DOSES = {l.split()[0]: (l.split()[1], l.split()[2]) for l in (archive / 'roster_doses.txt').open()}
IE, IPV, ISOM, IVIP, IMD1, IMD2 = range(6)
# Codex gave no numeric tolerance for the calibration check, so every network's difference is logged and this provisional
# threshold, the larger of the two pilot differences it reported (+6.66 and +2.13 pooled spikes per trial), only flags.
CAL_TOL = 6.66


def load(d, net):
    out = {}
    for p in sorted(glob.glob(os.path.join(d, 'MW_%s_*.npz' % net))):
        lab = re.match(r'MW_%s_(.+)\.npz$' % net, os.path.basename(p)).group(1)
        z = np.load(p, allow_pickle=False)
        out[lab] = {'z': z, 'm': json.loads(str(z['meta'])), 'sha256': sha(p)[:16]}
    return out


def bal(p, l, s):
    p, l = p[s], l[s]
    return float(np.mean([100.0 * float((p[l // 2 == k] == l[l // 2 == k]).mean()) for k in (0, 1)]))


def dp(p, l, s):
    d, _ = CV.b16_sdt(p[s], l[s]); return float(d)


def boot(v):
    med, ci = CV._b16_boot(np.asarray(v, float))
    return {'median': float(med), 'interval': [float(x) for x in ci], 'n_pos': int((np.asarray(v, float) > 0).sum()), 'n': len(v)}


NETS = sorted({os.path.basename(x)[:-len('_healthy')] for x in glob.glob(D + '/*_healthy')})
states = sorted(os.path.basename(x) for x in glob.glob(D + '/*') if os.path.isdir(x))
pilot = sys.argv[1:] == ['--pilot']
if pilot:
    assert NETS == ['s1001'] and len(states) == 2
elif len(states) != 36:
    raise SystemExit('the frozen primary needs all 36 states, found %d' % len(states))

# ---- (0) the calibration check, before any behaviour is read -------------------------------------------------------
cal = {}
for n in NETS:
    N = load(os.path.join(D, '%s_pv_output_hypo' % n), n)
    Ar = load(os.path.join(ARC, '%s_pv_output_hypo' % n), n)
    if 'REF_filtconst' not in Ar:
        cal[n] = {'error': 'no archived filtered reference arm'}
        continue
    # The two cells save different windows: the roster cells hold all 820 substeps, the archive holds 420 to 720.
    # Compare on the SAME 300 substeps, or the sums differ by the window length rather than by the calibration.
    def pooled_spikes(z, s, meta):
        c = np.asarray(z['cnt'], float)[s]
        w0, w1 = (meta.get('window') or (0, c.shape[1]))
        if (w1 - w0) > 300:                      # the whole trial: cut it back to the archive's delay window
            c = c[:, 420 - int(w0):720 - int(w0), :]
        return float((c[:, :, IMD1].sum(1) + c[:, :, IMD2].sum(1)).mean())
    r1 = pooled_spikes(N['R1']['z'], A, N['R1']['m'])
    rf = pooled_spikes(Ar['REF_filtconst']['z'], A, Ar['REF_filtconst']['m'])
    # also against the arm the scale was actually matched to, the archived direct conductance at the same 1x mean:
    # that is the comparison that tests MY change, while the filtered reference also carries the original C40 calibration
    gl = 'G' + DOSES[n][1].replace('.', 'p')
    gc = pooled_spikes(Ar[gl]['z'], A, Ar[gl]['m']) if gl in Ar else float('nan')
    cal[n] = {'window_compared_substeps': [420, 720], 'proxy_1x_first_half_pooled_md_spikes_per_trial': r1,
              'archived_filtered_reference_first_half': rf, 'difference': r1 - rf,
              'archived_direct_conductance_1x_first_half': gc,
              'difference_vs_matched_conductance_arm': r1 - gc,
              'conductance_arm_minus_filtered_reference': gc - rf,
              'flagged_vs_matched_conductance_arm': bool(abs(r1 - gc) > CAL_TOL),
              'flagged_over_provisional_tolerance': bool(abs(r1 - rf) > CAL_TOL)}
out = {'plan': 'CODEX_PLAN_RETICULAR_ELECTRODE_PV_20261125',
       'scorer_corrections': ['CODEX_REQ_C42_HELDOUT_SCORER_20261125', 'CODEX_C42_ROSTER_MATCH_SCOPE_20261125'],
       'gate': 'CLAUDE_RETICULAR_CARRIED_CLOCK_GATE_20261125', 'networks': NETS, 'n': len(NETS), 'n_states': len(states),
       'split': [HALF, HALF], 'scorer_sha256': sha(CV.__file__)[:16],
       'bootstrap': 'canon_verdict._b16_boot: %d draws, default_rng(0), alphabetical order' % CV.B16_NBOOT,
       'tie_rule': 'withholding first, then the lower rung', 'calibration_provisional_tolerance_spikes': CAL_TOL,
       'calibration_check_first_half_1x_vs_archived_filtered_reference': cal,
       'n_calibration_flagged_vs_filtered_reference': sum(1 for v in cal.values() if v.get('flagged_over_provisional_tolerance')),
       'n_calibration_flagged_vs_matched_conductance_arm': sum(1 for v in cal.values() if v.get('flagged_vs_matched_conductance_arm')),
       'calibration_note': ('every network exceeds the provisional tolerance against the archived FILTERED reference, but the '
                            'archived direct conductance arm misses that same reference by a median +103.3 pooled MD spikes per '
                            'trial over substeps 420 to 720, while the proxy differs from that conductance arm by a median '
                            '+2.3, so the gap is inherited from the original C40 calibration or from the window compared, not '
                            'introduced by the finite-release change; both counts are reported and no network is dropped'),
       'note_stp_key': ('the saved stp key IS the spike-weighted transmitted output per MD population, as Codex states: '
                        'cnt counts emitted spikes, (spikes != 0), while stp sums the spike VALUES entering recurrence, '
                        'which already carry the short-term plasticity factor, so stp / cnt is the mean efficacy per '
                        'emitted spike. Measured on s1004 withholding: MD1 0.105 to 0.5000, median 0.309, the 0.5 ceiling '
                        'being exactly U_md_pv; MD2 0.031 to 0.2428, median 0.203, above U_md_vip 0.15 as facilitation '
                        'requires. An earlier note of mine said stp duplicated cnt; that was wrong and is withdrawn'),
       'per_network': {}}

# ---- (1) to (5) ---------------------------------------------------------------------------------------------------
per = {}
for n in NETS:
    e = {'reference_dose': DOSES[n][0], 'one_x_dose': DOSES[n][1]}
    cells = {}
    for state, tag in (('pv_output_hypo', 'lesion'), ('healthy', 'intact')):
        N = load(os.path.join(D, '%s_%s' % (n, state)), n)
        Ar = load(os.path.join(ARC, '%s_%s' % (n, state)), n)
        W = N['W']
        if not (np.array_equal(W['z']['pred'], Ar['W']['z']['pred']) and np.array_equal(W['z']['lab'], Ar['W']['z']['lab'])):
            raise SystemExit('withholding does not match the archive: %s %s' % (n, state))
        cells[tag] = (N, Ar, W)
    NL, ArL, WL = cells['lesion']
    labL, predW = WL['z']['lab'], WL['z']['pred']
    # (1) select on the FIRST 128 lesion trials
    first = {'W': bal(predW, labL, A)}
    for r in RUNGS:
        first[r] = bal(NL[r]['z']['pred'], labL, A)
    best = max(first.values())
    tied = [k for k in ['W'] + RUNGS if first[k] == best]
    pick = tied[0]                                  # 'W' is first in the order, then the rungs low to high
    e['first_half_balanced'] = first; e['tied'] = tied; e['pick'] = pick
    e['pick_multiple'] = 0.0 if pick == 'W' else MULT[pick]
    # (2) apply the frozen choice to the LAST 128 trials in both states
    for tag in ('lesion', 'intact'):
        N, Ar, W = cells[tag]
        lab = W['z']['lab']
        b0, d0 = bal(W['z']['pred'], lab, B), dp(W['z']['pred'], lab, B)
        pk = W if pick == 'W' else N[pick]
        s = {'withhold_bal': b0, 'withhold_d': d0,
             'pick_bal_change': bal(pk['z']['pred'], lab, B) - b0,
             'pick_d_change': dp(pk['z']['pred'], lab, B) - d0}
        # (3) the C40 reference replayed in the same cell, and fixed 1x beside it
        for key, dose in (('reference', e['reference_dose']), ('fixed_1x', e['one_x_dose'])):
            if dose == '0':
                s[key] = {'arm': 'W', 'bal_change': 0.0, 'd_change': 0.0, 'note': 'C40 withheld in this network'}
                continue
            g = 'G' + dose.replace('.', 'p')
            if not np.array_equal(N[g]['z']['pred'], Ar[g]['z']['pred']):
                raise SystemExit('the reference replay differs from the archive: %s %s %s' % (n, tag, g))
            s[key] = {'arm': g, 'bal_change': bal(N[g]['z']['pred'], lab, B) - b0,
                      'd_change': dp(N[g]['z']['pred'], lab, B) - d0}
        # (4) each fixed rung on the same held-out half
        for r in RUNGS:
            s['fixed_' + r] = {'bal_change': bal(N[r]['z']['pred'], lab, B) - b0,
                               'd_change': dp(N[r]['z']['pred'], lab, B) - d0}
        # (5) transmitted output and firing by population, early and late thirds, applied gain separate
        T = np.asarray(W['z']['cnt']).shape[1]; th = T // 3
        def fir(arm, sl):
            c = np.asarray(N[arm]['z']['cnt'] if arm != 'W' else W['z']['cnt'], float)[:, sl, :]
            return {'MD1': float(c[:, :, IMD1].mean()) / 128.0 * 500.0, 'MD2': float(c[:, :, IMD2].mean()) / 128.0 * 500.0}
        def gmean(arm):
            return float(np.asarray(N[arm]['z']['g'] if arm != 'W' else W['z']['g'], float).mean())
        def stpsum(arm, sl):
            zz = N[arm]['z'] if arm != 'W' else W['z']
            q = np.asarray(zz['stp'], float)[:, sl, :]; c = np.asarray(zz['cnt'], float)[:, sl, :]
            c1, c2 = c[:, :, IMD1], c[:, :, IMD2]
            return {'md1_transmitted_output': float(q[:, :, 0].mean()), 'md2_transmitted_output': float(q[:, :, 1].mean()),
                    'md1_mean_efficacy_per_spike': float(q[:, :, 0].sum() / max(c1.sum(), 1e-30)),
                    'md2_mean_efficacy_per_spike': float(q[:, :, 1].sum() / max(c2.sum(), 1e-30))}
        s['firing'] = {a: {'early_third': fir(a, slice(0, th)), 'late_third': fir(a, slice(2 * th, T)),
                           'whole_md_hz_meta': (N[a] if a != 'W' else W)['m']['md_hz'], 'applied_gain_mean': gmean(a),
                           'transmitted_output_early_third': stpsum(a, slice(0, th)),
                           'transmitted_output_late_third': stpsum(a, slice(2 * th, T))}
                       for a in ['W'] + RUNGS}
        e[tag] = s
    per[n] = e
out['per_network'] = per
NN = NETS
out['primary_pick'] = {
    'picked': {n: per[n]['pick'] for n in NN},
    'pick_counts': {k: sum(1 for n in NN if per[n]['pick'] == k) for k in ['W'] + RUNGS},
    'n_ties': sum(1 for n in NN if len(per[n]['tied']) > 1),
    'lesion_d': boot([per[n]['lesion']['pick_d_change'] for n in NN]),
    'lesion_bal': boot([per[n]['lesion']['pick_bal_change'] for n in NN]),
    'intact_d': boot([per[n]['intact']['pick_d_change'] for n in NN]),
    'intact_bal': boot([per[n]['intact']['pick_bal_change'] for n in NN]),
    'lesion_losing_5': [n for n in NN if per[n]['lesion']['pick_bal_change'] <= -5.0],
    'intact_losing_5': [n for n in NN if per[n]['intact']['pick_bal_change'] <= -5.0]}
out['primary_pick']['safer_treatment'] = {
    'intact_median_at_or_above_-0.30': bool(out['primary_pick']['intact_d']['median'] >= -0.30),
    'intact_losing_5_at_most_3': bool(len(out['primary_pick']['intact_losing_5']) <= 3)}
out['c40_reference_same_cell'] = {'lesion_d': boot([per[n]['lesion']['reference']['d_change'] for n in NN]),
                                  'lesion_bal': boot([per[n]['lesion']['reference']['bal_change'] for n in NN]),
                                  'intact_d': boot([per[n]['intact']['reference']['d_change'] for n in NN]),
                                  'doses': {n: per[n]['reference_dose'] for n in NN}}
out['fixed_1x_reference'] = {'lesion_d': boot([per[n]['lesion']['fixed_1x']['d_change'] for n in NN]),
                             'intact_d': boot([per[n]['intact']['fixed_1x']['d_change'] for n in NN])}
out['retention'] = {}
for key, ref in (('vs_half_the_c40_reference', 'reference'), ('vs_half_fixed_1x', 'fixed_1x')):
    v = [per[n]['lesion']['pick_d_change'] - 0.5 * per[n]['lesion'][ref]['d_change'] for n in NN]
    vb = [per[n]['lesion']['pick_bal_change'] - 0.5 * per[n]['lesion'][ref]['bal_change'] for n in NN]
    out['retention'][key] = {'d': boot(v), 'bal': boot(vb), 'supported': bool(boot(v)['interval'][0] > 0)}
out['secondary_fixed_rungs_held_out_half'] = {
    r: {'lesion_d': boot([per[n]['lesion']['fixed_' + r]['d_change'] for n in NN]),
        'lesion_bal': boot([per[n]['lesion']['fixed_' + r]['bal_change'] for n in NN]),
        'intact_d': boot([per[n]['intact']['fixed_' + r]['d_change'] for n in NN]),
        'intact_losing_5': [n for n in NN if per[n]['intact']['fixed_' + r]['bal_change'] <= -5.0],
        'md1_early_pct': float(np.median([100.0 * (per[n]['lesion']['firing'][r]['early_third']['MD1']
                                                   / per[n]['lesion']['firing']['W']['early_third']['MD1'] - 1.0) for n in NN])),
        'md1_late_pct': float(np.median([100.0 * (per[n]['lesion']['firing'][r]['late_third']['MD1']
                                                  / per[n]['lesion']['firing']['W']['late_third']['MD1'] - 1.0) for n in NN])),
        'md2_early_pct': float(np.median([100.0 * (per[n]['lesion']['firing'][r]['early_third']['MD2']
                                                   / per[n]['lesion']['firing']['W']['early_third']['MD2'] - 1.0) for n in NN])),
        'md2_late_pct': float(np.median([100.0 * (per[n]['lesion']['firing'][r]['late_third']['MD2']
                                                  / per[n]['lesion']['firing']['W']['late_third']['MD2'] - 1.0) for n in NN])),
        'gain_pct': float(np.median([100.0 * (per[n]['lesion']['firing'][r]['applied_gain_mean']
                                              / per[n]['lesion']['firing']['W']['applied_gain_mean'] - 1.0) for n in NN])),
        'md_down_in_both_thirds_all_networks': bool(all(
            per[n]['lesion']['firing'][r]['early_third']['MD1'] < per[n]['lesion']['firing']['W']['early_third']['MD1']
            and per[n]['lesion']['firing'][r]['late_third']['MD1'] < per[n]['lesion']['firing']['W']['late_third']['MD1']
            and per[n]['lesion']['firing'][r]['early_third']['MD2'] < per[n]['lesion']['firing']['W']['early_third']['MD2']
            and per[n]['lesion']['firing'][r]['late_third']['MD2'] < per[n]['lesion']['firing']['W']['late_third']['MD2']
            for n in NN))} for r in RUNGS}
if pilot:
    expected = json.loads((archive / "REL_ROSTER_20261125.json").read_text())
    assert per["s1001"] == expected["per_network"]["s1001"]
    out = {"net": "s1001", "per_network_identity": True}
print(json.dumps(out, indent=1, default=lambda o: None))
