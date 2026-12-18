"""Network-paired C47 cortical gain-hold and prior PV-hold contrasts on the fixed 256 trials."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
from stimulus import stimulus

root=Path(__file__).resolve().parent
parent=root.parent
sys.path.insert(0,str(parent))
from score_seq2 import values, metrics, stats, full
names=metrics+('ignored_exact_all_pct','wrong_instructed_side_all_pct','ignored_opposite_all_pct','wrong_modality_all_pct','MD1_Hz','MD2_Hz')
raw=json.loads((parent/'L4_C47_SEQ2.json').read_text())
def counts(z,m):
    for k,row in zip(('cue','ctxhl','instructed_modality','tc','lab'),m[:5]):
        assert np.array_equal(z[k],row),k
    correct=m[4]==z['pred']; cross=m[2]!=(z['pred']//2); exact=(z['pred']==m[5])&(~m[6].astype(bool))
    assert not m[6].any()
    counts=[int(y.sum()) for y in (exact,~correct&~cross,cross&~exact,cross)]
    assert sum(counts[:3])+int(correct.sum())==256
    return counts
def read(n):
    from audit import sha
    meta=json.loads((root/f'{n}_audit.json').read_text())
    assert meta['network']==n
    m,h,profile=stimulus(n)
    out={}; event={}
    for a,d,tag in [('F',root/f'out_c47gk_{n}','off'),('U',root/f'out_c47gk_{n}','md1const'),('G',root/f'out_c47gk_{n}','gainhold'),('P',parent/f'out_seq2rec_{n}','hold')]:
        fn=d/f'MW_{n}_{tag}.npz'
        assert sha(fn)==(raw['raw_sha256'][str(fn)] if a=='P' else meta['output_hashes'][fn.name])
        with np.load(fn,allow_pickle=False) as z:
            rates=z['md_emitted'][:,0,:].sum(0)/(256*1.64*np.asarray(json.loads(str(z['meta']))['ncell'][-2:]))
            nn=counts(z,m); event[a]=nn; out[a]=np.r_[values(z,full),100.*np.array(nn)/256,rates]
    prior=raw['per_network'][n]
    for key,res in {'U-F':out['U']-out['F'],'U-B':out['U']-out['P'],'B-F':out['P']-out['F']}.items():
        assert np.allclose(res[:4],[prior[key][me] for me in metrics],atol=1.e-12,rtol=0)
    out.update({'U-F':out['U']-out['F'],'U-G':out['U']-out['G'],'G-F':out['G']-out['F'],
                'U-P':out['U']-out['P'],'P-F':out['P']-out['F'],'G-P':out['G']-out['P'],
                'G-F_minus_half_free':(out['G']-out['F'])-.5*(out['U']-out['F']),
                'U-G_minus_half_free':(out['U']-out['G'])-.5*(out['U']-out['F'])})
    return dict(arms_and_contrasts={k:dict(zip(names,map(float,v))) for k,v in out.items()},
                error_counts_exact_within_other_cross=event,stim_sha256=h,eval_profile=profile,
                tied_sides=int(m[6].sum()),nominal_vs_delivered_mismatches=int((m[5]!=m[7]).sum()),
                audit_sha256=sha(root/f'{n}_audit.json'))
def main():
    from audit import sha
    roster=sorted(raw['per_network'])
    assert len(roster)==16
    per={n:read(n) for n in roster}
    keys=next(iter(per.values()))['arms_and_contrasts'].keys()
    summary={k:{e:stats([p['arms_and_contrasts'][k][e] for p in per.values()]) for e in names} for k in keys}
    counts={a:np.array([p['error_counts_exact_within_other_cross'][a] for p in per.values()]).sum(0).tolist() for a in ('F','U','G','P')}
    sourcehash={n:sha(root/n) for n in ['PIN.txt','run.py','score.py','audit.py','stimulus.py']}
    result=dict(freeze=(root/'PIN.txt').read_text(),seed0=97526000,bootstrap_replicates=10000,bootstrap_seed=0,fresh_trials_per_network=256,
                description='F untreated; U selective MD1 suppression; G identical selection with whole-PFC gain held to F; P identical selection with PV input held to F; Hz uses actual spikes over 1.64 s and each MD population cell count.',
                raw_pv_hold_reference_sha256=sha(parent/'L4_C47_SEQ2.json'),files_sha256=sourcehash,per_network=per,
                totals_exact_within_opposite_cross=counts,summary=summary)
    dest=root/'C47_MD1_GAINHOLD_RESULTS_20261128.json'
    with dest.open('x') as fp: json.dump(result,fp,indent=2,allow_nan=False)
    print(sha(dest),flush=True)
if __name__=='__main__':main()
