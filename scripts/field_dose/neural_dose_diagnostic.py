"""Saved-archive signed field dose screen, C74 lane 3."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from scipy.stats import spearmanr

GAIN = Path('/var/tmp/alexdoran_paper1_finish_20261126')
PV = Path('/var/tmp/alexdoran_mdrel_20261125')
sys.path[:0] = [str(GAIN), '/var/tmp/alexdoran_pathmark_20261125']

from interaction_measures import mazzoni_causal_field
from score_remaining import choose, clock_dir, score
from signature_audit import T, boot, integrals, spectrum

A, B = slice(0, 128), slice(128, 256)
IDENTITY = ('lab', 'tc', 'cue', 'instructed_modality', 'ctxhl')
KEYS = ('dprime', 'balanced_points', 'look_points', 'listen_points')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_feature(archive, kind):
    if kind == 'gain':
        row = archive['field_pfc_mazzoni'][A]
        assert row.shape == (128, 300)
        power = np.mean(abs(spectrum(row)) ** 2, axis=0)
        return float(np.log(integrals(power, 300)[1]))
    e, i = (archive[k][A] for k in ('exc', 'inh'))
    assert e.shape == i.shape == (128, 820)
    signal = mazzoni_causal_field(e.ravel(), i.ravel())
    aligned = signal[:len(signal) // T * T].reshape(-1, T)
    power = np.mean(abs(spectrum(aligned)) ** 2, axis=0)
    _, slow, fast = integrals(power, T)
    return float(np.log(fast / slow))


def path_for(kind, net, state, arm):
    d = clock_dir(net, state) if kind == 'gain' else PV / 'roster' / f'{net}_{state}'
    return d / f'MW_{net}_{arm}.npz'


def state_data(kind, net, state, arms):
    scores, features, behaviors, sources = {}, {}, {}, {}
    identity, anchor = None, None
    seed, window = (95700000, [420, 720]) if kind == 'gain' else (97636000, [0, 820])
    field_keys = ('field_pfc_mazzoni',) if kind == 'gain' else ('exc', 'inh')
    lesioned = state != 'healthy'
    for arm in arms:
        path = path_for(kind, net, state, arm)
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z['meta']))
            assert meta['seed0'] == seed and meta['window'] == window
            expected_fault = state if lesioned else ''
            assert meta['fault'] == expected_fault and meta['n_trials'] == 256
            assert (meta['sev'] > 0) == lesioned
            arts = {k: z[k] for k in IDENTITY}
            assert len(z['pred']) == len(z['lab']) == 256
            if identity is None:
                identity, anchor = arts, meta['frozen_md5']
            assert anchor == meta['frozen_md5']
            assert all(np.array_equal(arts[k], identity[k]) for k in arts)
            if lesioned:
                features[arm] = read_feature(z, kind)
                behaviors[arm] = choose(z)
            scores[arm] = score(z, B)
        arrays = (*IDENTITY, 'pred', 'meta', *field_keys)
        with ZipFile(path) as z:
            sources[arm] = dict(path=str(path), crc32={
                k: f'{z.getinfo(k + ".npy").CRC:08x}' for k in arrays
            })
    return scores, features, behaviors, sources, identity, anchor


def analyze(kind):
    if kind == 'gain':
        states = ('gain_half', 'healthy')
        arms = ('off', 'q25', 'q50', 'q100')
        reference = GAIN / 'clock_results.json'
        old = json.loads(reference.read_text())
        old_picks = old['picks']
        assert len(old_picks) == 23
    else:
        states = ('pv_output_hypo', 'healthy')
        arms = ('W', 'R0p25', 'R0p5', 'R1', 'R2')
        reference = PV / 'REL_ROSTER_20261125.json'
        old = json.loads(reference.read_text())
        old_picks = {n: r['pick'] for n, r in old['per_network'].items()}
        assert len(old_picks) == 18
    off = arms[0]
    result = {}
    for n in sorted(old_picks):
        lesion, field, behavior, lsource, lid, lm = state_data(kind, n, states[0], arms)
        intact, _, _, isource, iid, im = state_data(kind, n, states[1], arms)
        assert all(np.array_equal(lid[k], iid[k]) for k in lid)
        changes = {a: field[a] - field[off] for a in arms}
        best = max(changes.values())
        choice = next((a for a in arms[1:] if changes[a] >= .5 * best), off) if best > 0 else off
        behavior_choice = max(arms, key=lambda a: behavior[a])
        assert behavior_choice == old_picks[n], (n, behavior_choice, old_picks[n])
        contrasts = {}
        for tag, scores in (('lesion', lesion), ('intact', intact)):
            contrasts[tag] = {
                'neural_minus_off': scores[choice] - scores[off],
                'behavior_minus_off': scores[behavior_choice] - scores[off],
                'neural_minus_behavior': scores[choice] - scores[behavior_choice],
            }
            contrasts[tag] = {k: v.tolist() for k, v in contrasts[tag].items()}
        benefit = [lesion[a][0] - lesion[off][0] for a in arms[1:]]
        rho = spearmanr([changes[a] for a in arms[1:]], benefit).statistic if len(set(benefit)) > 1 else None
        result[n] = dict(
            signed_marker=changes, neural_pick=choice, behavior_pick=behavior_choice,
            behavior_balanced_first_half={a: float(50 * b) for a, b in behavior.items()},
            contrast=contrasts, dose_evaluation_dprime_gain=dict(zip(arms[1:], benefit)),
            marker_vs_benefit_rho=None if rho is None else float(rho),
            identity={'checkpoint_model_fingerprint': [lm, im], 'matched_trial_arrays': True},
            source={'lesion': lsource, 'intact': isource},
        )
    summary = {}
    for state in ('lesion', 'intact'):
        summary[state] = {}
        for k in next(iter(result.values()))['contrast'][state]:
            vals = np.array([r['contrast'][state][k] for r in result.values()])
            summary[state][k] = dict(
                intervals=dict(zip(KEYS, zip(*boot(vals)))),
                improved_dp=int((vals[:, 0] > 0).sum()),
                improved_bal=int((vals[:, 1] > 0).sum()),
                losing_5=[n for n, row in zip(result, vals) if row[1] <= -5],
            )
    rhos = [r['marker_vs_benefit_rho'] for r in result.values() if r['marker_vs_benefit_rho'] is not None]
    return dict(
        networks=result, summary=summary,
        neural_dose_histogram=Counter(r['neural_pick'] for r in result.values()),
        behavior_dose_histogram=Counter(r['behavior_pick'] for r in result.values()),
        same_dose=sum(r['neural_pick'] == r['behavior_pick'] for r in result.values()),
        marker_vs_dprime_rho={'n': len(rhos), 'values': boot(rhos)} if rhos else None,
        signed_marker_intervals={a: boot([r['signed_marker'][a] for r in result.values()]) for a in arms},
        previous_behavior_result=str(reference), previous_behavior_sha256=sha(reference),
    )


if __name__ == '__main__':
    report = {'source_sha256': sha(__file__), 'field_owner_sha256': sha(sys.modules['interaction_measures'].__file__),
              'spectral_owner_sha256': sha(sys.modules['signature_audit'].__file__),
              'behavior_owner_sha256': sha(sys.modules['canon_verdict'].__file__), 'results': {}}
    for kind in ('gain', 'pv'):
        report['results'][kind] = analyze(kind)
        print('verified and scored', kind, flush=True)
    path = Path(__file__).with_name('neural_dose_diagnostic.json')
    part = path.with_suffix('.part')
    part.write_text(json.dumps(report, indent=1, allow_nan=False))
    part.replace(path)

