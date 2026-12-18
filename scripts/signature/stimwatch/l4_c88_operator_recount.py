"""Recount the C88 closed-circuit slopes and grouped internal-read decisions from archived arms."""
import hashlib, json
from pathlib import Path
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

root=Path('/var/tmp/alexdoran_stimwatch_20261126')
official=root/'CODEX_C86_MECHANISM_20261126.json'
src=json.loads(official.read_bytes())
split=json.loads((root/'STIM_WATCH_READ_20261126.json').read_bytes())
order=[n for a,b in zip(split['train'],split['test']) for n in (a,b)]
states=['gain_half','pyr_synaptic_gain_loss','pv_output_hypo','intact']
pair=states[:2]
def sha(b):return hashlib.sha256(b).hexdigest()
raw, trials, validated={}, {}, {}
for key,ref in src['source'].items():
    net,state,arm=key.split('|'); path=Path(ref['path'])
    assert sha(path.read_bytes())==ref['sha256']
    with np.load(path,allow_pickle=False) as a:
        meta=json.loads(a['meta'].item())
        assert (meta['net'],meta['fault'] or 'intact',meta['label'],meta['window'],meta['n_trials'],meta['seed0'])==(net,state,arm,[420,720],256,95700000)
        assert list(meta['pops'])==['E','PV','SOM','VIP','MD1','MD2']
        assert (arm=='off' or meta['abs130_scale']==int(arm[1:])/100)
        ident=sha(b''.join(a[k].tobytes() for k in ('cue','ctxhl','lab','tc','instructed_modality')))
        assert ident==ref['trial_sha256'] and ident==trials.setdefault(net,ident)
        c=a['curr']; eps=a['resid']; g=a['g']; counts=a['md_emitted']
        assert c.shape==(256,300,6,6) and counts.shape[0]==g.shape[0]==256
        md=counts[:,2,1].sum(dtype=np.float64)/(256*128*.6)
        pv=-c[:,:,0,1].mean(dtype=np.float64); som=-c[:,:,0,2].mean(dtype=np.float64)
        recurrent=(c[:,:,0,0]+eps[:,:,0]).mean(dtype=np.float64)
        raw[net,state,arm]=np.array([md,g.mean(dtype=np.float64),recurrent,pv,som,np.log(som/pv)])
        names=['md2_hz','gain','recurrence','pv','som','log_som_pv']
        np.testing.assert_allclose(raw[net,state,arm],[ref['values'][k] for k in names],rtol=2e-12,atol=2e-12)
        validated[key]=[str(path),ref['sha256'],ident]
d={(n,s,a):v-raw[n,s,'off'] for (n,s,a),v in raw.items() if a!='off'}
nets=[n for n in order if all((n,s,'q50') in d for s in pair)]
assert len(nets)==15
sec={}
for n in nets:
    for s in pair:
        for dose in ('q25','q50','q100'):
            if (n,s,dose) not in d:continue
            m,g,r,*_=d[n,s,dose]; assert abs(m)>1e-9 and abs(g)>1e-9
            y=np.array([g/m,r/g]); key='|'.join([n,s,dose])
            np.testing.assert_allclose(y,[src['changes'][key][k] for k in ['gain_per_md2_hz','recurrence_per_gain']],atol=1e-12)
            sec[key]=y.tolist()
ix=np.random.default_rng(0).integers(0,15,(10000,15))
def triple(v):
    sd=np.median(v[ix],axis=1)
    return list(map(float,[np.median(v),*np.percentile(sd,[2.5,97.5])]))
stats={}
for idx,key in enumerate(['gain_per_MD2_Hz','recurrent_current_per_gain']):
    a,b=[np.asarray([sec['|'.join([n,s,'q50'])][idx] for n in nets]) for s in pair]
    stats[key]={'gain':triple(a),'recurrent':triple(b),'paired_difference':triple(a-b),'lower':int(sum(a<b)),'higher':int(sum(a>b))}
stats['gain_per_MD2_Hz_dose']={dose:triple(np.asarray([sec['|'.join([n,pair[0],dose])][0] for n in nets])) for dose in ['q25','q50','q100']}
scored={}
for task in ['A_stage1','A_stage2','B_som']:
    ids=[(n,s) for n in (order if task=='A_stage1' else nets) for s in (states if task=='A_stage1' else pair) if (n,s,'off') in raw]
    x=np.array([([raw[n,s,'off'][5]] if task=='A_stage1' else d[n,s,'q50'][:4] if task=='A_stage2' else [d[n,s,'q50'][5]]) for n,s in ids])
    y=np.asarray([('PV' if s==states[2] else 'other') if task=='A_stage1' else s for n,s in ids]);groups=np.asarray([n for n,s in ids])
    for mode in ['grouped_loo','original_half']:
        hold=[[n] for n in dict.fromkeys(groups)] if mode=='grouped_loo' else [split['test']]
        pred={}
        for h in hold:
            test=np.isin(groups,h)
            assert not (set(groups[test])&set(groups[~test]))
            model=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto') if task=='A_stage2' else LogisticRegression(class_weight='balanced',random_state=0)
            clf=make_pipeline(StandardScaler(),model);clf.fit(x[~test],y[~test])
            for i,q in zip(np.flatnonzero(test),clf.predict(x[test])):pred[ids[i]]=(y[i],str(q))
        ref=src['results'][task][mode]; truth_out={ (r['net'],r['state']):(r['truth'],r['prediction']) for r in ref['predictions']}
        assert pred==truth_out,(task,mode)
        truth,guess=zip(*pred.values());acc=float(balanced_accuracy_score(truth,guess));cm=confusion_matrix(truth,guess).tolist()
        assert acc==ref['balanced_accuracy'] and cm==ref['confusion']
        scored[task+'|'+mode]={'balanced_accuracy':acc,'confusion':cm,'calls':{'|'.join(k):v for k,v in pred.items()}}
out={'parent':str(official),'parent_sha256':sha(official.read_bytes()),'script_sha256':sha(Path(__file__).read_bytes()),'raw_sha256_and_trial_hashes':validated,'checks':{'raw_arms':len(raw),'source_values':len(raw)*6,'networks_paired':len(nets),'hard_predictions':sum(len(r['calls']) for r in scored.values()),'mismatch':0},'per_network_finite_difference_ratios':sec,'network_order':nets,'operator_summary':stats,'classifier_results':scored}
dest=root/'L4_C88_OPERATOR_RECOUNT_20261126.json';s=json.dumps(out,indent=2,sort_keys=True)
assert not dest.exists() or dest.read_text()==s
if not dest.exists():dest.write_text(s)
print(sha(dest.read_bytes()),dest,stats,out['checks'],{key:v['balanced_accuracy'] for key,v in scored.items()},flush=True)