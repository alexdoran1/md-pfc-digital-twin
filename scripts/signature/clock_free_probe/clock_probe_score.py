"""C86/D2 fixed-window, held-network recording scorer. Never import the acquisition launcher."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.signal import get_window, periodogram
from scipy.special import logsumexp, softmax
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(Path.home() / 'fig4_loopread_20261119'))
import interaction_measures_pinned_20261119 as im

FS, OFFSET, BLOCK, LANES = 500, 175, 1600, 4
STATES = ('E', 'G', 'H', 'P')
MODES = ('response', 'listening', 'off_off', 'settled', 'unblanked')
LEVELS = (0., .25, .5, 1.)
N_BOOT = 10000
FIELDS = ('field_pfc_mazzoni', 'field_md_current')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def qualified_inputs(receipts, roster):
    """Qualify the whole roster and both pilot gates before opening any recordings."""
    expected = {(n, s) for n, cfg in roster.items() for s in STATES
                if s != 'G' or cfg[s] != '-'}
    assert len(expected) == 63 and ('s1011', 'G') not in expected
    pilots = {('s1001', 'G'), ('s1003', 'E')}
    sources, zero = {}, False
    for receipt in receipts:
        for line in receipt.read_text().splitlines():
            if not line.strip().startswith('{'):
                continue
            record = json.loads(line)
            if record.get('status') != 'cell_pass':
                continue
            pair = (record['net'], record['state'])
            parent = Path(record['path']).parent
            expected_dir = 'C86D2b_{}_{}_{}'.format(record['phase'], *pair)
            if parent.name != expected_dir or parent.parent.resolve() != ROOT:
                raise ValueError(('cell suffix disagrees with recorded network/state', parent, pair))
            if record['phase'] == 'zero':
                zero |= pair == ('s1001', 'G')
                continue
            if pair not in expected or record['phase'] not in ('roster', 'pilot'):
                raise ValueError(('unregistered cell', record))
            if (record['phase'] == 'pilot') != (pair in pilots):
                raise ValueError(('unexpected pilot or substitute', pair))
            if pair in pilots and not (record['paired_md_hz_diff'] > 0):
                raise ValueError(('pilot did not increase MD firing', pair))
            identity = (Path(record['path']).resolve(), record['sha256'])
            if pair in sources and sources[pair] != identity:
                raise ValueError(('conflicting success receipts', pair))
            sources[pair] = identity
    if not zero or set(sources) != expected:
        raise ValueError(('incomplete technical qualification', zero, sorted(expected - set(sources))))
    for (net, state), (path, checksum) in sources.items():
        if path.parent.parent.resolve() != ROOT or not path.is_file():
            raise ValueError(('invalid recording path', path))
        command = json.loads((path.parent / 'command.json').read_text())
        cfg = roster[net]
        if command['inputs'][cfg['ck_workpc']] != cfg['sha_dl'] or not command['voltage_replay']:
            raise ValueError(('checkpoint/voltage receipt mismatch', net, state))
        if digest(path) != checksum or digest(path.parent / 'schedule.npz') != command['inputs'][str(path.parent / 'schedule.npz')]:
            raise ValueError(('recording/schedule hash mismatch', path))
    return sources


def schedule(length):
    k = np.arange(length)
    on = (k >= OFFSET) & (((k - OFFSET) // BLOCK) % 2 == 1)
    pulses = np.rint(np.arange(int(np.ceil(length * .26))) / .26).astype(int)
    pulses = pulses[pulses < length]
    return pulses[on[pulses]]


def read_fields(path):
    """The decoder's complete acquisition interface: two field channels and logged device pulses."""
    with np.load(path, allow_pickle=False) as data:
        fields = np.stack([data['replay_exact|' + name] for name in FIELDS], axis=-1)
        gate = data['replay_exact|gate']
    with np.load(path.parent / 'schedule.npz', allow_pickle=False) as spec:
        levels = spec['level']
    length = len(fields)
    if fields.shape != (length, LANES, 2) or length < 64 * FS or not np.isfinite(fields).all():
        raise ValueError(('invalid fields', path, fields.shape))
    pulses = schedule(length)
    planned = np.zeros(length, bool)
    planned[pulses] = True
    if (gate.shape != levels.shape or gate.shape != (length, LANES)
            or not np.array_equal(gate, levels != 0) or not np.all(gate == planned[:, None])):
        raise ValueError(('mismatch in logged device pulses', path))
    return fields, pulses


def contact_summary(fields):
    """One row per chain: broad PFC, PFC fast/slow, broad MD, fast MSC, PFC slow share."""
    n = len(fields)
    freq, psd = periodogram(fields, FS, axis=0, window='hann', detrend='constant')
    def energy(lo, hi):
        return psd[(freq >= lo) & (freq < hi)].sum(0) * (FS / n)
    broad, slow, fast = energy(1, 60), energy(1, 8), energy(13, 60)
    # One chain per prediction: average 256-sample Welch segments inside this block only.
    seg = np.lib.stride_tricks.sliding_window_view(fields, 256, axis=0)[::128]
    seg = (seg - seg.mean(-1, keepdims=True)) * get_window('hann', 256)
    spectra = np.fft.rfft(seg, axis=-1).transpose(1, 0, 2, 3)
    coherence = im.msc_from_spectra(spectra[:, :, 0], spectra[:, :, 1])
    fc = np.fft.rfftfreq(256, 1/FS)
    msc = coherence[:, (fc >= 13) & (fc < 60)].mean(1)
    if np.any(broad <= 0) or np.any(slow[:, 0] <= 0) or np.any(fast[:, 0] <= 0):
        raise ValueError('zero field power in a registered read')
    return np.column_stack((np.log(broad[:, 0]), np.log(fast[:, 0] / slow[:, 0]),
                            np.log(broad[:, 1]), msc, np.log(slow[:, 0] / broad[:, 0])))


def paired_features(a, b, mask):
    """Use identical observed offsets in both arms; trim unsupported edges before interpolating."""
    good = np.flatnonzero(~mask)
    if len(good) < 256:
        raise ValueError('insufficient observable samples')
    take = slice(good[0], good[-1] + 1)
    mask = mask[take]
    def summarize(raw):
        values = raw[take]
        if mask.any():
            values = np.stack([im.gapfill_linear(col, mask)
                               for col in values.reshape(len(values), -1).T], 1).reshape(values.shape)
        return contact_summary(values)
    before, after = summarize(a), summarize(b)
    return np.column_stack((before, after[:, :4] - before[:, :4]))


def windows(fields, pulses):
    """Elapsed off/on blocks, chronology within chain. No task boundary or labels accepted here."""
    n = len(fields)
    physical = im.blank_mask_from_pulses(pulses, n, blank=2)
    packs = {k: [] for k in MODES}
    coverage = []
    for beg in range(OFFSET, n - 2*BLOCK + 1, 2*BLOCK):
        off, on = fields[beg:beg+BLOCK], fields[beg+BLOCK:beg+2*BLOCK]
        om = physical[beg:beg+BLOCK]
        am = physical[beg+BLOCK:beg+2*BLOCK]
        identical = om | am
        if not (.49 < am.mean() < .55):
            raise ValueError(('pulse-blank fraction out of range', beg, am.mean()))
        coverage.append(float(identical.mean()))
        response = paired_features(off, on, identical)
        packs['response'].append(response)
        # Listening has no future on-field sample, and uses only actual preceding pulse-tail blanks.
        passive = paired_features(off, off, om)
        packs['listening'].append(passive)
        # Copy the ON pulse-site pattern to both OFF halves, union any real preceding pulse tail.
        half = BLOCK // 2
        sham_mask = am[:half] | om[:half] | om[half:]
        packs['off_off'].append(paired_features(off[:half], off[half:], sham_mask))
        # Equal duration sensitivity; omit 100 ms from both ends' leading edges.
        packs['settled'].append(paired_features(off[50:], on[50:], identical[50:]))
        packs['unblanked'].append(paired_features(off, on, np.zeros(BLOCK, bool)))
    if not coverage:
        raise ValueError('no complete off/on pair')
    return {k: np.concatenate(v) for k,v in packs.items()}, coverage


def noise_draw(fields, seed):
    """One independent, continuous mouse-shaped series per contact and chain; vary level by scaling."""
    draws = []
    for j, params in enumerate((im.LFP_NOISE_MOUSE_PFC, im.LFP_NOISE_MOUSE_MD)):
        signal = fields[:, :, j]
        eps = im.lfp_measurement_noise(np.zeros(signal.shape), fs=FS, params=params,
                                      evoked_scale=1., evoked_to_background=1., axis=0, seed=seed + j)
        starts = range(OFFSET, len(signal) - 2*BLOCK + 1, 2*BLOCK)
        paired = np.concatenate([signal[t:t+2*BLOCK] for t in starts], axis=0)
        sd = paired.std(0)
        if not np.all(sd > 0):
            raise ValueError('zero recording noise reference')
        draws.append(eps * sd)
    return np.stack(draws, axis=-1)


def extract(sources):
    db, manifests = {}, {}
    for i, (pair, (path, sha)) in enumerate(sorted(sources.items())):
        fields, pulses = read_fields(path)
        clean, cover = windows(fields, pulses)
        # Hardware-only validation: inject large pulse artifacts into one completed pair.
        # Every blanked read must be invariant; no state label or alternative simulation is used.
        end = OFFSET + 2*BLOCK
        contaminated = fields[:end].copy()
        pulse0 = pulses[pulses < end]
        contaminated[im.blank_mask_from_pulses(pulse0, end, blank=2)] += 1e8
        challenge, _ = windows(contaminated, pulse0)
        for mode in ('response','settled','listening','off_off'):
            if not np.array_equal(clean[mode][:LANES], challenge[mode]):
                raise ValueError(('artifact invariance gate failed; do not classify', pair, mode))
        db[pair] = {('clean', 0.): clean}
        for role_no, role in enumerate(('train','test')):
            eps = noise_draw(fields, 8611000 + i*8 + role_no*2)
            for level in LEVELS[1:]:
                db[pair][role, level] = windows(fields + level*eps, pulses)[0]
        manifests[':'.join(pair)] = dict(path=str(path), sha256=sha, pairs=len(cover), lanes=fields.shape[1],
                                         min_blank=min(cover),max_blank=max(cover))
    return db, manifests



class Discriminant:
    """Training-only scaling, equal priors, and optionally intercept-only noise calibration."""
    def __init__(self, values, labels):
        self.scale = StandardScaler().fit(values)
        cats = np.unique(labels)
        self.model = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto',
                                                 priors=np.full(len(cats), 1/len(cats)))
        self.model.fit(self.scale.transform(values), labels)
        self.classes = self.model.classes_
        self.offset = np.zeros(len(self.classes))

    def logits(self, values):
        d = self.model.decision_function(self.scale.transform(values))
        return np.column_stack((np.zeros_like(d), d)) if d.ndim == 1 else d

    def calibrate(self, values, labels):
        base = self.logits(values)
        idx = np.searchsorted(self.classes, labels)
        counts = np.bincount(idx, minlength=len(self.classes))
        weights = 1 / (len(counts) * counts[idx])
        def objective(free):
            shifted = base + np.r_[free, 0.]
            logp = shifted - logsumexp(shifted, axis=1, keepdims=True)
            grad = softmax(shifted, axis=1)
            grad[np.arange(len(idx)), idx] -= 1
            return -(weights * logp[np.arange(len(idx)), idx]).sum(), (grad.T @ weights)[:-1]
        result = minimize(objective, self.offset[:-1], jac=True, method='L-BFGS-B',
                          options={'maxiter': 120, 'ftol': 1e-12})
        if not result.success:
            raise ValueError(('intercept calibration failed', result.message))
        self.offset = np.r_[result.x, 0.]

    def predict(self, values):
        return self.classes[(self.logits(values) + self.offset).argmax(1)]


def predict_fold(x, y, evaluated, family, mode, noisy_cal=None):
    passive = mode == 'listening'
    first = [1]                                    # PFC off fast/slow
    original = [0, 1, 2, 3] if passive else [5, 6, 7, 8]
    second = [4, 1, 2, 3] if passive else [4, 6, 7, 8]
    def run(mask, cols, labels):
        m = Discriminant(x[mask][:, cols], labels)
        if noisy_cal is not None:
            m.calibrate(noisy_cal[mask][:, cols], labels)
        return m.predict(evaluated[:, cols])
    ge = np.isin(y, ('G','E'))
    if family == 'four_features':
        four = run(np.ones(len(y), bool), original, y)
        binary = run(ge, original, y[ge])
    else:
        nonpv = y != 'P'
        pv = run(np.ones(len(y), bool), first, np.where(nonpv, 'other', 'pv')) == 'pv'
        four = run(nonpv, second, y[nonpv])
        four[pv] = 'P'
        binary = run(ge, second, y[ge])
    return binary, four


def matrix(y, p, classes):
    return np.array([[(p[y == a] == b).sum() for b in classes] for a in classes], int)


def summary(records):
    """Equal-network, equal-state recall; missing s1011 G excluded only from the paired contrast."""
    ids = sorted(records)
    counts4 = np.array([r['four'] for r in (records[n] for n in ids)])
    counts2 = np.array([r['two'] for r in (records[n] for n in ids)])
    four_n = counts4.sum(2)
    two_n = counts2.sum(2)
    both = (two_n > 0).all(1)
    if not both.any():
        raise ValueError('no network has paired gain and recurrent states')
    b = counts2[both]
    # STATES order E,G,H,P. Predicted H/P count as errors in the four-state decision.
    rec2 = b.diagonal(axis1=1, axis2=2) / b.sum(2)
    rec4 = counts4.diagonal(axis1=1, axis2=2) / np.where(four_n > 0, four_n, np.nan)
    pernet = np.column_stack((rec2.mean(1),rec4[both, :2].mean(1)))
    idx = np.random.default_rng(20261126).integers(len(pernet), size=(N_BOOT,len(pernet)))
    ci = np.percentile(pernet[idx].mean(1), [2.5,97.5], axis=0)
    def report(i):
        return dict(mean=float(pernet[:,i].mean()),ci95=ci[:,i].tolist(),
                    median=float(np.median(pernet[:,i])), per_net=dict(zip(np.array(ids)[both],pernet[:,i].tolist())))
    return dict(binary_GE=report(0),four_state_GE=report(1),
                binary_GE_correct_recall=dict(zip(STATES[:2],rec2.mean(0).tolist())),
                four_state_equal_network_recall=dict(zip(STATES,np.nanmean(rec4,0).tolist())),
                four_state_total=counts4.sum(0).tolist(),four_state_state_n=four_n.sum(0).tolist(),
                binary_total_paired=b.sum(0).tolist(),paired_networks=int(both.sum()),
                per_network={n:dict(four=counts4[i].tolist(),binary=counts2[i].tolist())
                             for i,n in enumerate(ids)})


def assemble(db, pairs, role, level, mode, drift=1.):
    source = ('clean',0.) if level == 0 else (role,level)
    arrays = [db[p][source][mode] for p in pairs]
    x = np.concatenate(arrays)
    if drift != 1. and mode != 'listening':
        # Scaling the second read's voltage in both contacts by k multiplies powers by k^2.
        # Ratio and MSC do not change. Applying this feature-space change avoids numerical recomputation.
        x = x.copy()
        x[:, [5,7]] += 2*np.log(drift)
    y = np.concatenate([np.full(len(v), p[1]) for v,p in zip(arrays,pairs)])
    return x,y


def write_prediction_audit(path, db, predictions, manifests):
    """Export only the registered 0.5 SD matched fits; row IDs apply across all modes."""
    pairs = sorted(db)
    counts = [len(db[p]['test', .5]['response']) for p in pairs]
    if any(count % LANES for count in counts):
        raise ValueError('partial chain group in per-window audit')
    net = np.repeat([n for n, _ in pairs], counts)
    state = np.repeat([s for _, s in pairs], counts)
    ordinal = np.concatenate([np.arange(count) for count in counts])
    folds = np.unique(net)
    held = folds[:, None] == net
    payload = dict(network=net, state=state, chain=ordinal % LANES, block=ordinal // LANES,
                   fold_networks=folds, train_mask=~held, test_mask=held,
                   prediction_columns=['binary_GE','actual_four_way'],
                   class_order=list(STATES), noise_scale=.5, fit='matched_noise_fit',
                   scorer_sha256=digest(Path(__file__)),
                   source_cells=[':'.join(p) for p in pairs],
                   source_sha256=[manifests[':'.join(p)]['sha256'] for p in pairs],
                   indexing='zero-based; block is the consecutive complete OFF/ON pair after 175 elapsed samples')
    for mode in MODES:
        for role in ('train', 'test'):
            values, labels = assemble(db, pairs, role, .5, mode)
            if not np.array_equal(labels, state):
                raise ValueError('feature rows disagree with audit labels')
            payload[f'{mode}__{role}_features'] = values
        for family in ('four_features','two_stage'):
            key = f'{mode}__{family}__predictions'
            held_labels, binary, four = np.concatenate(predictions[key]).T
            if not np.array_equal(held_labels, state):
                raise ValueError('held-out predictions disagree with audit labels')
            payload[key] = np.column_stack((binary, four))
    tmp = path.with_suffix('.npz.tmp')
    with tmp.open('xb') as stream:
        np.savez_compressed(stream, **payload)
    tmp.replace(path)


def score(db, modes=MODES, levels=LEVELS, prediction_audit=None):
    ids = sorted({n for n,_ in db})
    out = {}
    for mode in modes:
        for level in levels:
            # Drifts apply between the two completed blocks. Clean and primary noise both tested.
            scenarios = [('clean' if not level else 'fixed_clean', 0., False, 1.)]
            if level:
                scenarios += [('matched_noise_fit', level,False,1.),('intercept_recal',0.,True,1.)]
            if level in (0.,.5) and mode == 'response':
                scenarios += [('fixed_clean_drift_down',0.,False,.9),('fixed_clean_drift_up',0.,False,1.1)]
            for calibration,train_level,recal,drift in scenarios:
                for family in ('four_features','two_stage'):
                    records = {}
                    collect = prediction_audit is not None and level == .5 and calibration == 'matched_noise_fit'
                    if collect:
                        audit_rows = []
                    for net in ids:
                        train = sorted(p for p in db if p[0] != net)
                        test = sorted(p for p in db if p[0] == net)
                        x,y = assemble(db,train,'train',train_level,mode)
                        z,truth = assemble(db,test,'test',level,mode,drift)
                        c = assemble(db,train,'train',level,mode)[0] if recal else None
                        binary,four = predict_fold(x,y,z,family,mode,c)
                        if collect:
                            audit_rows.append(np.column_stack((truth,binary,four)))
                        primary = np.isin(truth,STATES[:2])
                        records[net] = dict(two=matrix(truth[primary],binary[primary],STATES[:2]),
                                            four=matrix(truth,four,STATES))
                    key = ':'.join((mode,f'{level:g}',calibration,family))
                    out[key] = summary(records)
                    if collect:
                        prediction_audit[f'{mode}__{family}__predictions'] = audit_rows
    return out


def selftest():
    # No files from an experiment opened here.
    rng = np.random.default_rng(33)
    size = OFFSET + 2*BLOCK*2 + 124
    pulses = schedule(size)
    f = rng.normal(size=(size,LANES,2))
    mask = im.blank_mask_from_pulses(pulses, size, blank=2)
    corrupted = f.copy(); corrupted[mask] += 1e8
    a, cover = windows(f,pulses)
    b, _ = windows(corrupted,pulses)
    for mode in ('response','settled','listening','off_off'):
        np.testing.assert_allclose(a[mode],b[mode],atol=0,rtol=0)
    assert not np.allclose(a['unblanked'],b['unblanked'])
    assert a['response'].shape == (2*LANES,9)
    f[OFFSET+4*BLOCK:] = 1e12
    after,_ = windows(f,pulses)
    np.testing.assert_array_equal(a['response'],after['response'])
    eps0,eps1 = noise_draw(f,200),noise_draw(f,202)
    assert abs(np.corrcoef(eps0.ravel(),eps1.ravel())[0,1]) < .12
    off = rng.normal(size=(BLOCK,LANES,2))
    r = paired_features(off,off,np.zeros(BLOCK,bool))
    np.testing.assert_allclose(r[:,5:],0,atol=1e-12)
    freq_pair = paired_features(off,off*1.1,np.zeros(BLOCK,bool))
    np.testing.assert_allclose(freq_pair[:,5:]-r[:,5:],np.tile([2*np.log(1.1),0,2*np.log(1.1),0],(LANES,1)),atol=1e-12)
    db = {}
    for n in range(5):
        for k,s in enumerate(STATES):
            if n==0 and s=='G': continue
            x=rng.normal(0,.03,(10+n,9))
            x[:,[1,4,5,6,7,8]] += k * 2
            db['n'+str(n),s]={}
            for role,lev in [('clean',0.),('train',.5),('test',.5)]:
                db['n'+str(n),s][role,lev]={'response':x+rng.normal(0,.001,x.shape)}
    test=score(db,modes=('response',),levels=(0.,.5))
    counted=test['response:0.5:matched_noise_fit:four_features']
    assert counted['paired_networks']==4 and counted['binary_GE']['mean']==1
    assert counted['four_state_state_n'][1] == 50 and counted['four_state_state_n'][0] == 60
    assert all(v['binary_GE']['mean']==1 for v in test.values())
    # Network-balanced recall must survive a 100:1 imbalance in the number of windows.
    mats = {n:{'four':np.eye(4,dtype=int)*k, 'two':np.eye(2,dtype=int)*k}
            for n,k in [('a',10),('b',1000)]}
    mats['a']['two'] = mats['a']['two'][::-1].copy()
    assert summary(mats)['binary_GE']['mean'] == .5
    print('PASS: mask rejection, causal edges, sham, drift, independent noise, held-network class balance and missing-G accounting')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selftest', action='store_true')
    parser.add_argument('--receipts', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT/'C86_D2_SCORE_20261126.json')
    parser.add_argument('--prediction-audit', type=Path, metavar='OUTPUT.npz',
                        help='Write 0.5 SD matched-fit features, fold roles and held-window predictions.')
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if not args.receipts:
        parser.error('specify the qualified pilot and full-roster JSONL receipts')
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.prediction_audit is not None:
        if args.prediction_audit.suffix.lower() != '.npz' or args.prediction_audit.resolve() == args.output.resolve():
            parser.error('the prediction audit requires a separate .npz output path')
        if args.prediction_audit.exists():
            raise FileExistsError(args.prediction_audit)
    roster = json.loads((ROOT/'C86_D2_ROSTER_20261126.json').read_text())
    inputs = qualified_inputs(args.receipts, roster)
    db, manifests = extract(inputs)
    audit = {} if args.prediction_audit is not None else None
    results = score(db, prediction_audit=audit)
    primary = {k:v for k,v in results.items() if k.startswith('response:0.5:')}
    differences = {}
    for key, result in primary.items():
        _, level, fit, family = key.split(':')
        if fit not in ('fixed_clean', 'matched_noise_fit', 'intercept_recal'):
            continue
        for ctrl in ('listening', 'off_off'):
            baseline = results[':'.join((ctrl,level,fit,family))]
            for endpoint in ('binary_GE','four_state_GE'):
                active = result[endpoint]['per_net']
                other = baseline[endpoint]['per_net']
                assert active.keys() == other.keys()
                x = np.array([active[n] - other[n] for n in sorted(active)])
                ix = np.random.default_rng(20261126).integers(len(x), size=(N_BOOT,len(x)))
                differences[':'.join((fit,family,endpoint,'minus_'+ctrl))] = dict(
                    mean=float(x.mean()), ci95=np.quantile(x[ix].mean(1),[.025,.975]).tolist(),
                    n=len(x))
    top = {k:{'binary_GE':v['binary_GE']['mean'],'four_state_GE':v['four_state_GE']['mean'],
              'binary_threshold_met':v['binary_GE']['mean']>=.80,
              'four_state_GE_threshold_met':v['four_state_GE']['mean']>=.80} for k,v in primary.items()}
    output = dict(primary=top, paired_active_minus_controls=differences, results=results, cells=manifests, state_order=STATES,
                  paired_class_order=STATES[:2], raw_read_order=['off_log_pfc','off_log_fast_slow','off_log_md','off_msc','off_log_slow_share','delta_log_pfc','delta_fast_slow','delta_log_md','delta_msc'],
                  primary_decision='matched_noise_fit, 0.5 SD, response, forced G/E and separately actual four-state G/E recalls; report both registered families',
                  noise='Independent measured mouse spectral shapes by training/testing role and contact/chain. One complete draw per role reused across noise levels. SD specified on the complete paired field per chain in the external noise simulator.',
                  limitations='Numerical pulse blanking only. No measured chronic artifacts, prospective networks, closed-loop behavioral outcomes, or independent confirmation. Known state is used only for training labels and scoring.',
                  acquisition_sha256=digest(ROOT/'clock_probe_roster.py'),scorer_sha256=digest(Path(__file__)),
                  measure_sha256=digest(Path(im.__file__)),receipts={str(p):digest(p) for p in args.receipts})
    temp=args.output.with_suffix('.json.tmp')
    with temp.open('x') as f:
        json.dump(output,f,allow_nan=False,separators=(',',':'))
    if audit is not None:
        write_prediction_audit(args.prediction_audit, db, audit, manifests)
    temp.replace(args.output)
    print(json.dumps(top,indent=2))


if __name__ == '__main__':
    main()

