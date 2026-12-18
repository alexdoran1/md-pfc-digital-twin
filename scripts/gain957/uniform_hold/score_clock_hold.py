"""C78 gate and score using the original C59 trial and waveform archives."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(os.environ['PAPER1_UNIFORM_HOLD_ARCHIVE'])
SCRIPTS = Path(__file__).resolve().parents[2]
REF = SCRIPTS.parent / 'data/archived/gain957/clock_results.json'
sys.path[:0] = [str(SCRIPTS / 'gain957'), str(SCRIPTS / 'signature')]
from score_remaining import clock_dir, score
from signature_audit import boot

METRICS = ('dprime', 'balanced_points', 'look_points', 'listen_points')
PHYSICAL_KEYS = ('abs130_scale','abs130_amp','abs130_clock_events','abs130_pfc_command',
                 'kick_intended','kick_deliverable_ub','clipped_fraction_ub','q_u')
IDENTITY_KEYS = ('lab', 'tc', 'cue', 'instructed_modality', 'ctxhl')


def same(a, b, key):
    x, y = a[key], b[key]
    return np.array_equal(x, y, equal_nan=np.issubdtype(x.dtype, np.inexact))


def exact(a, b):
    keys = sorted(k for k in list(b.files) if k != 'meta' and not k.startswith(('gp_', 'K_')) and k != 'gainpat')
    mismatch = [k for k in keys if k not in a.files or not same(a,b,k)]
    assert not mismatch, (a.zip.filename, b.zip.filename, 'non-identical arrays', mismatch)
    return keys


def meta(a):
    return json.loads(str(a['meta']))


def check(net, pilot):
    stage = 'pilot' if pilot else 'roster'
    d = ROOT / f'c78_abshold_{stage}_{net}'
    exit = json.loads((d/'exit.json').read_text())
    assert exit['exit'] == 0
    evaluator = json.loads((d/'evaluator.json').read_text())
    assert evaluator['checks']['ALL_HARD_PASS'] is True
    cmd = json.loads((d/'command.json').read_text())
    origin = clock_dir(net,'gain_half')
    refcmd = json.loads((origin/'command.json').read_text())
    checkpoint = next(p for p in cmd['inputs'] if p.endswith('.pt'))
    table = next(p for p in cmd['inputs'] if p.endswith('fp_sw_w_const_p130_a100.npz'))
    assert all(refcmd['inputs'][p] == cmd['inputs'][p] for p in (checkpoint, table))
    arms = ['off','q50','q100','hold_q50','hold_q100']
    if pilot:
        arms += ['zero'] + (['self_off','self_q50'] if net=='s1001' else ['self_q100'])
    a = {k: np.load(d/f'MW_{net}_{k}.npz',allow_pickle=False) for k in arms}
    comparisons, frozen, doses = {}, {}, {}
    try:
        for k,v in a.items():
            m=meta(v)
            assert m['net']==net and m['fault']=='gain_half' and m['n_trials']==256
            assert m['seed0']==95700000 and m['window']==[420,720]
            assert np.isclose(m['sev'],meta(a['off'])['sev'],atol=0,rtol=0)
            assert all(same(v,a['off'],j) for j in IDENTITY_KEYS)
            for j in ('g','gcell','winrate','curr','resid','exc','inh','field_pfc_mazzoni'):
                assert np.isfinite(v[j]).all(), (net,k,j)
            assert v['winrate'].shape==(256,4,6) and np.min(v['winrate']) >= 0
            assert np.all(v['winrate'].mean((0,1)) > 0)  # every population remains active
        for k in ('off','q50','q100'):
            with np.load(origin/f'MW_{net}_{k}.npz',allow_pickle=False) as v:
                assert meta(v)['sev']==meta(a[k])['sev'] and meta(v)['md_hz']==meta(a[k])['md_hz']
                comparisons[k] = exact(a[k],v)
                if k!='off':assert all(meta(v)[p]==meta(a[k])[p] for p in PHYSICAL_KEYS)
        for dose,k in [('q50','hold_q50'),('q100','hold_q100')]:
            m,g=meta(a[dose]),meta(a[k])
            assert all(m[p]==g[p] for p in PHYSICAL_KEYS), (net,k,'command drift')
            assert g['abs130_clock_events']==54580 and g['abs130_pfc_command']==0
            assert g['clipped_fraction_ub']==0 and g['abs130_scale']==(.5 if dose=='q50' else 1.)
            assert int(a[k]['K_trial_steps_checked'])==820*256
            assert np.array_equal(a[k]['K_vector_max_abs_error'],[0.,0.])
            assert np.array_equal(a[k]['gainpat'][1:3],[820*4,4])
            hold_vars=('g','gcell','gp_Emean','gp_Espread')
            assert all(same(a[k],a['off'],j) for j in hold_vars), (net,k,'applied hold')
            frozen[k]=dict(steps=int(a[k]['K_trial_steps_checked']), held_arrays=hold_vars,
                           max_error=a[k]['K_vector_max_abs_error'].tolist())
            doses[k]={p:g[p] for p in PHYSICAL_KEYS}
        md={k:meta(a[k])['md_hz'] for k in a}
        if pilot:
            assert md['q50']>md['off'], (net,'wrong input direction',md)
            comparisons['zero'] = exact(a['zero'],a['off'])
            for k in a:
                if k.startswith('self_'):
                    comparisons[k] = exact(a[k],a[k.removeprefix('self_')])
        checked=dict(net=net,stage=stage,seconds=exit['seconds'],archive=str(origin),
                     exact_arrays=comparisons,holds=frozen,md_hz=md,commands=doses)
        return checked
    finally:
        for v in a.values():
            v.close()


def report(roster):
    rows, gates = {}, {}
    for n in roster:
        pilot = n in ('s1001','s1003')
        stage = 'pilot' if pilot else 'roster'
        gates[n] = check(n,pilot)
        archived=clock_dir(n,'healthy')
        folder=ROOT/f'c78_abshold_{stage}_{n}'
        r={'lesion':{},'intact':{}}
        for mode, d, arms in [('lesion',folder,('off','q50','q100','hold_q50','hold_q100')),
                              ('intact',archived,('off','q50','q100'))]:
            for arm in arms:
                with np.load(d/f'MW_{n}_{arm}.npz',allow_pickle=False) as z:
                    r[mode][arm]=score(z,slice(128,256)).tolist()
        rows[n]=r
    out={}
    for dose in ('q50','q100'):
        H=f'hold_{dose}'
        def values(tag, arm):
            return np.asarray([r[tag][arm] for r in rows.values()])
        off,stim,held=[values('lesion',a) for a in ('off',dose,H)]
        outcome={'stim_minus_off':stim-off,'hold_minus_off':held-off,'benefit_removed':stim-held,
                 'removed_minus_half_benefit':(stim-held)-.5*(stim-off),
                 'intact_stim_minus_off':values('intact',dose)-values('intact','off')}
        out[dose]={k:dict(intervals=dict(zip(METRICS,zip(*boot(v)))),
                         improved_dprime=int(sum(v[:,0]>0)),
                         worsened_five_points=[n for n,x in zip(roster,v) if x[1] <= -5])
                   for k,v in outcome.items()}
    return dict(networks=rows, gates=gates, metrics=METRICS, final128=out,
                reference=str(REF), reference_sha256=hashlib.sha256(REF.read_bytes()).hexdigest())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--gate',nargs='+')
    p.add_argument('--score',action='store_true')
    p.add_argument('--pilot',action='store_true')
    args=p.parse_args()
    nets=json.loads(REF.read_text())['networks']
    assert len(nets)==len(set(nets))==23
    if args.pilot:
        assert not (args.score or args.gate)
        actual = report(['s1001'])
        expected = json.loads((REF.parent/'c78_clockfree_gain_hold.json').read_text())
        assert actual['networks']['s1001']==expected['networks']['s1001']
        print(json.dumps({'network':'s1001','scores_identical':True,'hold_checks':actual['gates']['s1001']['holds']}))
    elif args.gate:
        assert not (args.score or args.pilot) and set(args.gate).issubset({'s1001','s1003'})
        for n in args.gate:
            out=ROOT/f'c78_gate_{n}.json'
            result=check(n,True)
            out.write_text(json.dumps(result,indent=2))
            print(n,'entry checks passed',result['seconds'],result['md_hz']['off'],result['md_hz']['q50'])
    else:
        assert args.score and all((ROOT/f'c78_gate_{n}.json').exists() for n in ('s1001','s1003'))
        out=Path(os.environ['PAPER1_SCORE_OUT'])
        assert not out.exists()
        result=report(nets)
        result['scorer_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        tmp=out.with_suffix('.part')
        tmp.write_text(json.dumps(result,indent=2,allow_nan=False))
        tmp.replace(out)
        print(out)

