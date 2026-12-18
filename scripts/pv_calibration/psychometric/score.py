from pathlib import Path
import csv, hashlib, json, sys
import numpy as np
sys.path.insert(0, str(Path.home()/'remote-work/ZFINAL_20261001/scripts/OUTPUT'))
sys.path.insert(0, '/var/tmp/alexdoran_qtr_20261125/scorer')
import canon_verdict as cv

here=Path(__file__).resolve().parent
root=here.parent
prior=json.loads((root/'CODEX_C42_HELDOUT_RECOUNT_20261125.json').read_text())
nets=sorted(prior['per_network'])
states=('intact','untreated_pv','treated_pv','treated_intact')
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def summary(v):
    a=np.asarray(v,dtype=float)
    med,ci=cv._b16_boot(a)
    return [med,*ci]
def counts_to_scores(p,y):
    table=np.zeros((4,4),dtype=int)
    assert p.shape==y.shape==(128,) and np.all(np.isin(p,[0,1,2,3])) and np.all(np.isin(y,[0,1,2,3]))
    np.add.at(table,(y,p),1)
    sizes=[int(table[:2].sum()),int(table[2:].sum())]
    look=100*table.diagonal()[:2].sum()/sizes[0];listen=100*table.diagonal()[2:].sum()/sizes[1]
    return dict(balanced=float((look+listen)/2),accuracy=float(100*np.trace(table)/table.sum()),look=float(look),listen=float(listen),dprime=float(cv.b16_sdt(p,y)[0]),p_visual_given_visual=float(table[:2,:2].sum()/sizes[0]),p_visual_given_auditory=float(table[2:,:2].sum()/sizes[1]),confusion_true_by_pred=table.tolist())
def resolve_paths(n,level,pick):
    if level=='65':
        pairs=[('healthy','W'),('pv_output_hypo','W'),('pv_output_hypo',pick),('healthy',pick)]
        return [root/'roster'/f'{n}_{st}'/f'MW_{n}_{a}.npz' for st,a in pairs]
    p=here/f'{n}_{level}'
    assert (p/'exit_code.txt').read_text().strip()=='0'
    jpath,=(p/'dbs_write').glob('*.json')
    j=json.loads(jpath.read_text())
    assert np.isclose(j['args']['pcoh_conflict'],int(level)/100) and j['mode']=='mechwire'
    assert j['ckpt']==roster[n]['checkpoint']
    assert '[DBS] DONE' in (here/(p.name+'.log')).read_text()
    if pick!='W':
        log=(here/(p.name+'.log')).read_text().splitlines();record=[next(x for x in log if x.startswith('[MDREL] arm '+a+' ')).split(' multiple ')[1] for a in [pick,'H'+pick]]
        assert record[0]==record[1] and 'pulses 54580 ' in record[0]
        ref=(root/'logs'/f'ros_{n}_pv_output_hypo.log').read_text().splitlines()
        assert next(x for x in ref if x.startswith('[MDREL] arm '+pick+' ')).split(' multiple ')[1]==record[0]
    return [p/f'MW_{n}_{a}.npz' for a in ('HW','W',pick,'HW' if pick=='W' else 'H'+pick)]
def load_cell(n,level,pick):
    paths=resolve_paths(n,level,pick); trials=None; data=[]
    for st,path in zip(states,paths):
        with np.load(path,allow_pickle=False) as z:
            meta=json.loads(str(z['meta'])); state='pv_output_hypo' if st in ('treated_pv','untreated_pv') else 'healthy'
            assert meta['seed0']==97636000 and meta['n_trials']==256 and meta['net']==n
            assert meta['fault']==('' if state=='healthy' else state) and meta['sev']==roster[n]['states'][state]['severity']
            assert np.array_equal(z['lab']//2,z['instructed_modality'])
            ids=[z[k] for k in ('cue','ctxhl','tc','lab','instructed_modality')]
            if trials is not None:
                assert all(np.array_equal(a,b) for a,b in zip(trials,ids))
            else:trials=ids
            v=counts_to_scores(z['pred'][128:],z['lab'][128:]);v['archive']=str(path);v['sha256']=sha(path);data.append(v)
    return dict(zip(states,data))
plan=Path.home()/'b12_b15_20261123/mdcond_run_20261124/roster18.json'
roster=json.loads(plan.read_text())['A8_PAIRED_HARM_20261124']['roster']
def main():
    assert set(nets)==set(roster) and len(nets)==18 and (here/'identity.txt').is_file() and (here/'done.txt').is_file()
    metrics=('balanced','accuracy','look','listen','dprime','p_visual_given_visual','p_visual_given_auditory')
    contrasts={'deficit':('intact','untreated_pv'),'benefit':('treated_pv','untreated_pv'),'residual':('treated_pv','intact'),'intact_cost':('treated_intact','intact')}
    out={'plan_sha256':sha(here/'plan.json'),'cohort_plan_sha256':sha(plan),'dose_audit_sha256':sha(root/'CODEX_C42_HELDOUT_RECOUNT_20261125.json'),'score_sha256':sha(Path(__file__)),'canonical_scorer_sha256':sha(Path(cv.__file__)),'score_trials_zero_based':[128,256],'per_network':{},'summaries':{}}
    for level in ('55','65','80'):
        data={n:load_cell(n,level,prior['per_network'][n]['pick']) for n in nets}
        bystate={st:{k:summary([cell[st][k] for cell in data.values()]) for k in metrics} for st in states}
        paired={name:{k:summary([cell[a][k]-cell[b][k] for cell in data.values()]) for k in metrics} for name,(a,b) in contrasts.items()}
        for n,values in data.items():out['per_network'].setdefault(n,{'selected':prior['per_network'][n]['pick']})[level]=values
        matrix=np.array([[cell[st]['balanced'] for st in states] for cell in data.values()])
        h,u,t,h_on=matrix.T; idx=np.random.default_rng(0).integers(len(nets),size=(10000,len(nets)))
        boot_gap=np.median((t-h)[idx],axis=1)
        sim=np.percentile(boot_gap,[2.5/3,100-2.5/3]).tolist()
        # Ratio of sums weights equally-sized networks and avoids division by near-zero individual deficits.
        recovered=100*(t-u).sum()/(h-u).sum()
        boot_fraction=100*(t-u)[idx].sum(1)/(h-u)[idx].sum(1)
        out['summaries'][level]=dict(state=bystate,paired=paired,residual_simultaneous_CI=sim,within_two_points=int((abs(t-h)<=2).sum()),intact_large_losses=int((h_on-h<=-5).sum()),lesion_better=int((t>u).sum()),recovered_percent_of_pooled_network_deficit=[float(recovered),*np.percentile(boot_fraction,[2.5,97.5]).tolist()])
        print(level,'balanced',np.round([bystate[st]['balanced'][0] for st in states],3),'benefit',np.round(paired['benefit']['balanced'],3),'residual',np.round(paired['residual']['balanced'],3),'sim',np.round(sim,3),'recovered%',round(recovered,2))
    out['sampled_curve_equivalent_2pp']=bool(all(v['residual_simultaneous_CI'][0]>=-2 and v['residual_simultaneous_CI'][1]<=2 for v in out['summaries'].values()))
    with (here/'curve.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['cue_congruence','state_or_comparison','metric','paired_network_median','lower95','upper95'])
        for k,v in out['summaries'].items():
            for st,measures in {**v['state'],**v['paired']}.items():
                for m,interval in measures.items(): w.writerow([int(k)/100,st,m,*interval])
    (here/'result.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('equivalent:',out['sampled_curve_equivalent_2pp'],'sha256',sha(here/'result.json'))

if __name__=='__main__':
    main()
