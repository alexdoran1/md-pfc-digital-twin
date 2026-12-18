from pathlib import Path
import csv, json, sys
import numpy as np
here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root/'psychometric_20261126'))
from score import counts_to_scores, sha, summary

states=('pv','ee','intact')
arms=('W','R0p25','R0p5','R1','R2')
metrics=('balanced','dprime','look','listen')
plan=json.loads((here/'plan.json').read_text())
roster=plan['A8_PAIRED_HARM_20261124']['roster']
c42=json.loads((root/'CODEX_C42_HELDOUT_RECOUNT_20261125.json').read_text())['per_network']
nets=sorted(roster)
draw=np.random.default_rng(0).integers(len(nets),size=(10000,len(nets)))
def source(n,st,a):
    directory=(here/n) if st=='ee' else root/'roster'/(n+('_healthy' if st=='intact' else '_pv_output_hypo'))
    return directory/f'MW_{n}_{a}.npz'
def measured(path,n,st,arm,ref):
    with np.load(path, allow_pickle=False) as z:
        meta=json.loads(str(z['meta']));fault={'ee':'pyr_synaptic_gain_loss','pv':'pv_output_hypo','intact':''}[st]
        expected=roster[n]['states'][fault or 'healthy']['severity']
        assert (meta['fault'],meta['sev'],meta['net'],meta['seed0'],meta['n_trials'],meta['label'],meta['window'])==(fault,expected,n,97636000,256,arm,[0,820])
        for k in ('tc','lab','instructed_modality','cue','ctxhl'):
            assert np.array_equal(z[k],ref[k]),(path,k)
        assert np.array_equal(z['lab']//2,z['instructed_modality'])
        def behavior(sl):
            sc=counts_to_scores(z['pred'][sl],z['lab'][sl])
            return {k:sc[k] for k in metrics}
        cnt=z['cnt'][128:,:,4:6]
        assert meta['pops'][4:6]==['MD1','MD2']
        hz=cnt.sum(axis=1).mean(axis=0)/np.array(meta['ncell'][4:6])/(820*.002)
        return dict(first=behavior(slice(0,128)),held=behavior(slice(128,256)),hz=hz.tolist(),path=str(path),sha256=sha(path))
def boot_adjusted(v):
    return float(np.quantile(np.median(np.asarray(v)[draw],axis=1),.05/28))
def summarize(fx):
    sc={}
    for st in states:
        vals=np.array([fx[n][st] for n in nets]); d=vals[:,1]; b=vals[:,0]; lower=boot_adjusted(d)
        sc[st]={'metrics':{k:summary(vals[:,j]) for j,k in enumerate(metrics)},'dprime_lower_adjusted':lower,'positive_balanced':int((b>0).sum()),'positive_dprime':int((d>0).sum()),'lose_5pp':int((b<=-5).sum()),'lose_5pp_or_0p20d':int(((b<=-5)|(d<-.20)).sum()),'compensation':bool(np.median(d)>=.30 and lower>0 and np.median(b)>=3),'preservation':bool(lower>=-.10 and np.median(b)>=-2 and ((b<=-5)|(d<-.20)).sum()<=2)}
    dif=np.array([np.array(fx[n]['pv'])-fx[n]['ee'] for n in nets])
    sc['effect_PV_minus_EE_same_settings']={k:summary(dif[:,j]) for j,k in enumerate(metrics)}
    return sc
assert len(nets)==16 and (here/'identity.txt').is_file() and (here/'done.txt').is_file()
data={}
for n in nets:
    d=here/n; assert (d/'exit_code.txt').read_text().strip()=='0'
    log=(here/(n+'.log')).read_text(); assert '[DBS] DONE' in log
    j=json.loads(next((d/'dbs_write').glob('*.json')).read_text());assert j['ckpt']==roster[n]['checkpoint'] and j['args']['pcoh_conflict']==.65
    original=(root/'logs'/f'ros_{n}_pv_output_hypo.log').read_text().splitlines()
    for arm in arms[1:]:
        start='[MDREL] arm '+arm+' '
        new,=[x for x in log.splitlines() if x.startswith(start)]; old,=[x for x in original if x.startswith(start)]
        assert new==old,(n,arm,'delivered conductance')
    with np.load(source(n,'intact','W')) as h:
        ref={k:h[k] for k in ('tc','lab','instructed_modality','cue','ctxhl')}
    results={st:{a:measured(source(n,st,a),n,st,a,ref) for a in arms} for st in states}
    pick={st:max(arms,key=lambda a:results[st][a]['first']['balanced']) for st in ('pv','ee')}
    assert pick['pv']==plan['pv_choice'][n]==c42[n]['pick']
    for st,idx in [('pv','lesion'),('intact','intact')]:
        for a in arms:
            got=[results[st][a]['held'][k]-results[st]['W']['held'][k] for k in ('balanced','dprime')]
            assert np.allclose(got,c42[n][idx][a],atol=1e-8),(n,st,a)
    data[n]=dict(selected=pick,measurements=results)
policies={'C42_PV_dose':lambda n:data[n]['selected']['pv'],'EE_behavior_dose':lambda n:data[n]['selected']['ee']}
policies.update({a:(lambda n,a=a:a) for a in arms[1:]})
out={'plan_sha256':sha(here/'plan.json'),'scorer_sha256':sha(Path(__file__)),'metrics':list(metrics),'per_network':data,'policies':{}}
for name,choose in policies.items():
    delta={}; hz={}
    for n in nets:
        a=choose(n);meas=data[n]['measurements']
        delta[n]={st:[meas[st][a]['held'][k]-meas[st]['W']['held'][k] for k in metrics] for st in states}
        hz[n]={st:(np.array(meas[st][a]['hz'])-meas[st]['W']['hz']).tolist() for st in states}
    out['policies'][name]=summarize(delta)
    out['policies'][name]['md1_md2_EE_hz_changes']=[summary([hz[n]['ee'][j] for n in nets]) for j in range(2)]
    out['policies'][name]['both_MD_groups_lowered_EE']=sum(all(v<0 for v in hz[n]['ee']) for n in nets)
    out['policies'][name]['nonzero_doses']=sum(choose(n)!='W' for n in nets)
    out['policies'][name]['chosen_rungs']={a:sum(choose(n)==a for n in nets) for a in arms}
    row=out['policies'][name]
    print(name,'EE bal',np.round(row['ee']['metrics']['balanced'],3),'EE dprime',np.round(row['ee']['metrics']['dprime'],3),'intact',np.round(row['intact']['metrics']['balanced'],3),'pass',row['ee']['compensation'],row['intact']['preservation'])
with (here/'comparison.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['policy','state','metric','change_median','lower95','upper95'])
    for k,res in out['policies'].items():
        for st in states:
            for metric,it in res[st]['metrics'].items():w.writerow([k,st,metric,*it])
(here/'result.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')
print('result_sha256',sha(here/'result.json'))
