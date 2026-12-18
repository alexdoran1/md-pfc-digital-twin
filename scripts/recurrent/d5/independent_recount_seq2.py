from pathlib import Path
import json,hashlib
from collections import Counter
G=Path('/var/tmp/alexdoran_paper1_finish_20261126/lane4_gain_seq97526000')
P=Path('/var/tmp/alexdoran_paper1_l4_pvseq_20261126')
original=json.loads((G.parent/'clock_results.json').read_text())
gpicks=original['picks'];gn=sorted(gpicks)
pv={n:('G'+dose.replace('.','p') if float(dose) else 'W') for n,dose,one in (r.split() for r in (P/'inputs/roster_doses.txt').read_text().splitlines())}
prp=json.loads((P/'inputs/REL_ROSTER_20261125.json').read_text())['primary_pick']['picked']
pn=sorted(pv); rn=sorted(f.stem.removeprefix('ph_') for f in Path('/var/tmp/alexdoran_pvhold_20261125/specs').glob('ph_s*.txt'))
assert len(gn)==23 and len(pn)==18 and set(pv)==set(prp) and len(rn)==16
def clock(n,st,c):
    stage='pilot' if c==65 and n in ('s1001','s1003') else 'roster'
    return G/f'abs130_{stage}_{n}_{st}_seq97526000_p{c}'
def hgain(n):
    return G/f"hold_{'pilot' if n in ('s1001','s1003') else 'roster'}_{n}_seq97526000"
def runsets():
    defs={}
    for c in (55,65,80):
        arms=['off','q25','q50','q100'] if c==65 else ['off','q100']
        defs[f'gain_p{c}']=[(clock(n,st,c),n,arms) for n in gn for st in ('gain_half','healthy')]
    defs['gain_hold']=[(hgain(n),n,['F','U','B']) for n in gn]
    defs['C40']=[(P/f'release_{n}_{st}',n,['W',pv[n]]) for n in pn for st in ('pv_output_hypo','healthy')]
    defs['C42']=[(P/f'release_{n}_{st}',n,['W',prp[n]]) for n in pn for st in ('pv_output_hypo','healthy')]
    defs['C55']=[(P/f'held_{n}_pv_output_hypo',n,['W',pv[n],pv[n].replace('G','H')]) for n in pn]
    defs['C47']=[(P/f'out_seq2rec_{n}',n,['off','md1const','hold']) for n in rn]
    return defs
def completed(path,n,arms):
    f=path/('exit.json' if path.parent==G else 'exit_code.txt')
    if not f.is_file(): return False
    if f.name=='exit.json': ok=json.loads(f.read_text())['exit']==0
    else: ok=f.read_text().strip()=='0'
    return ok and all((path/f'MW_{n}_{arm}.npz').is_file() for arm in arms)
R=runsets()
def status():
    return {k:[sum(completed(*r) for r in rows),len(rows)] for k,rows in R.items()}
import numpy as np
from scipy.special import ndtri
def score4(p,l):
    grid=np.zeros((4,4),np.int64); p=np.asarray(p); l=np.asarray(l)
    assert p.shape==l.shape and np.isin(p,range(4)).all() and np.isin(l,range(4)).all()
    np.add.at(grid,(l,p),1)
    totals=grid.reshape(2,2,4).sum((1,2)); assert (totals>0).all()
    aud=grid[:,2:].reshape(2,2,2).sum((1,2))
    zs=ndtri((aud+.5)/(totals+1))
    correct=100*(grid.diagonal().reshape(2,2).sum(1)/totals)
    return np.array([zs[1]-zs[0],correct.mean(),correct[0],correct[1]])
def est(v):
    v=np.asarray(v,dtype=float);n=len(v); assert np.isfinite(v).all()
    draws=np.random.default_rng(0).integers(n,size=(10000,n))
    return np.vstack((np.median(v,axis=0),np.percentile(np.median(v[draws],axis=1),[2.5,97.5],axis=0))).T
def hold(F,U,B):
    return {'U-F':U-F,'U-B':U-B,'B-F':B-F,'half_excess':(U-B)-.5*(U-F)}
def allstats(v,seeds):
    v=np.asarray(v)
    return dict(estimates=est(v).tolist(),positive={str(i):[n for n,x in zip(seeds,v[:,i]) if x>0] for i in range(4)},lost5_bal=[n for n,x in zip(seeds,v[:,1]) if x<=-5.])
def digest(path):
    z=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):z.update(chunk)
    return z.hexdigest()
def recount(endpoint):
    group = ['gain_p55','gain_p65','gain_p80'] if endpoint=='gain_curve' else [endpoint]
    if any(not completed(*entry) for k in group for entry in R[k]): return None
    if any(k.startswith('gain') for k in group):
        if not (G/'seq2gate_results.json').is_file():return None
    elif not (P/'gate_pass.json').is_file():return None
    full=endpoint in ['gain_hold','C47']
    import collections
    tids={}; scores={}; signed={}; measures={}; inputs={}; checked=0
    for k in group:
        records={}
        for path,n,alarms in R[k]:
            key=(k,n); st='intact' if '_healthy_' in path.name or path.name.endswith('_healthy') else 'lesion'
            by=records.setdefault(n,{}).setdefault(st,{})
            if k=='gain_hold':
                with np.load(path/f'MW_{n}_B.npz',allow_pickle=False) as b,np.load(path/f'MW_{n}_F.npz',allow_pickle=False) as f,np.load(path/f'MW_{n}_U.npz',allow_pickle=False) as u:
                    assert int(b['K_trial_steps_checked'])==820*256 and np.array_equal(b['K_vector_max_abs_error'],[0.,0.])
                    for key in ('g','gcell','gp_Emean','gp_Espread'):assert np.array_equal(b[key],f[key])
                    bm,um=[json.loads(str(z['meta'])) for z in (b,u)]
                    assert all(bm[a]==um[a] for a in ('path','q_u','stim_unfiltered','kick_intended','kick_deliverable_ub'))
            if k=='C55' and pv[n]!='W':
                with np.load(path/f'MW_{n}_W.npz',allow_pickle=False) as f,np.load(path/('MW_'+n+'_'+pv[n].replace('G','H')+'.npz'),allow_pickle=False) as b:
                    assert np.array_equal(b['g'],f['g']) and np.array_equal(b['gcell'],f['gcell'])
                    assert np.array_equal(b['gainpat'],[0.,3280.,4.,0.])
            if k=='C47':
                with np.load(path/f'MW_{n}_hold.npz',allow_pickle=False) as b:
                    assert b['route'][2]==2*256*820*819 and b['route'][0]>0
            for arm in dict.fromkeys(alarms):
                f=path/('MW_'+n+'_'+arm+'.npz')
                inputs[str(f)]=digest(f)
                with np.load(f,allow_pickle=False) as z:
                    meta=json.loads(str(z['meta']))
                    assert meta['seed0']==97526000 and meta['n_trials']==256
                    l=z['lab']; p=z['pred']
                    ids=[z[a] for a in ['lab','tc','cue','ctxhl','instructed_modality']]
                    assert l.shape==p.shape==(256,) and np.array_equal(ids[-1],l//2)
                    if key not in tids:tids[key]=ids
                    else:assert all(np.array_equal(u,v) for u,v in zip(tids[key],ids))
                    sl=slice(None) if full else slice(128,256)
                    by[arm]=score4(p[sl],l[sl]); checked+=1
                    assert np.isfinite(z['cnt']).all() and np.isfinite(meta['md_hz']) and meta['md_hz']>0
        scores[k]=records
        seeds=sorted(records)
        def collect(key,rows): 
            signed[key]=dict(zip(seeds,np.array(rows).tolist()));measures[key]=allstats(rows,seeds)
        if k.startswith('gain_p'):
            for st in ['lesion','intact']:
                for arm in (['q25','q50','q100','pick'] if k=='gain_p65' else ['q100']):
                    collect(k+'_'+st+'_'+arm,[records[n][st][gpicks[n] if arm=='pick' else arm]-records[n][st]['off'] for n in seeds])
            F,U,H,I=[np.array([records[n][st][a] for n in seeds]) for st,a in [('lesion','off'),('lesion','q100'),('intact','off'),('intact','q100')]]
            for name,m in zip(['gain_off','gain_full','intact_off','intact_full'],[F,U,H,I]):measures[k+'_'+name+'_absolute']=allstats(m,seeds)
            collect(k+'_residual_to_intact',U-H)
            measures[k+'_pooled_recovery']=float((U[:,1]-F[:,1]).sum()/(H[:,1]-F[:,1]).sum())
        elif k in ('C40','C42'):
            for st in ['lesion','intact']:
                pick=pv if k=='C40' else prp
                collect(k+'_'+st,[records[n][st][pick[n]]-records[n][st]['W'] for n in seeds])
        else:
            contrasts=[]
            for n in seeds:
                z=records[n]['lesion']
                labels= R[k][seeds.index(n)][2]
                contrasts.append(hold(*[z[a] for a in labels]))
            for name in ('U-F','U-B','B-F','half_excess'):
                collect(k+'_'+name,[v[name] for v in contrasts])
    h=hashlib.sha256()
    for f,d in sorted(inputs.items()): h.update((f+' '+d+'\n').encode())
    return dict(independent_method='four-by-four choices with half-count SDT, paired network median, seed 0 bootstrap of 10000; strict positive counts; sorted frozen seeds and identical trial metadata',seed0=97526000,endpoint=endpoint,checked=checked,archive_sha256=inputs,manifest_sha256=h.hexdigest(),per_network=signed,summary=measures)
def compare(rec):
    endpoint=rec['endpoint'];ga=endpoint.startswith('gain')
    if ga:
        file={'gain_p65':'seq2dose_results.json','gain_hold':'seq2hold_results.json','gain_curve':'seq2curve_results.json'}[endpoint]
        t=G/file
    else:t=P/'L4_PV_RECURRENT_SEQ2.json'
    if not t.exists():return None
    owner=json.loads(t.read_text()); checks=[]; counts=[]; hashes=0
    def verify(a,b,label):
        dx=float(np.max(np.abs(np.array(a,dtype=float)-np.array(b,dtype=float))))
        checks.append((dx,label))
    def match_counts(a,b,label):
        counts.append((set(a)==set(b) if isinstance(a,list) else a==b,label))
    if ga:
        for path,h in rec['archive_sha256'].items():
            assert h==owner['raw_sha256'][str(Path(path).relative_to(G))];hashes+=1
    else:
        for path,h in rec['archive_sha256'].items():
            if path not in owner['raw_sha256']:
                assert endpoint=='C40' and 'pv_output_hypo' in path
                continue
            assert h==owner['raw_sha256'][path];hashes+=1
    names=['dprime','balanced_points','look_points','listen_points']
    gnms=['dprime','balanced','look','listen']
    for key,v in rec['per_network'].items():
        a,b=(None,None)
        if endpoint=='gain_hold':
            kind=key[len('gain_hold_'):]; key2={'U-F':'U_minus_F','U-B':'U_minus_B','B-F':'B_minus_F','half_excess':'half_benefit'}[kind]
            sm=owner['summary'][key2]
            for n,vv in v.items():
                arr=owner['by_network'][n]['scores'];f,u,bb=[np.array(arr[x]) for x in 'FUB']
                verify(vv,hold(f,u,bb)[kind],(n,key))
        elif endpoint in ('gain_p65','gain_curve'):
            _,coh,st,arm=key.split('_',3); lev=coh[1:]
            st0='gain_half' if st=='lesion' else 'healthy'
            if endpoint=='gain_p65' and st=='residual':continue
            if endpoint=='gain_curve' and arm not in ['q100','to_intact']:continue
            mapped='paired_benefit' if st=='lesion' else ('intact_change' if st=='intact' else 'residual_to_intact')
            sm=owner['summary'][st0][arm] if endpoint=='gain_p65' else owner['summary'][lev][mapped]
            for n,vv in v.items():
                raw=owner['by_network'][n][lev]
                if st=='residual':vec=np.array(raw['gain_half']['q100'])-raw['healthy']['off']
                else:vec=np.array(raw[st0][arm])-raw[st0]['off']
                verify(vv,vec,(n,key))
        elif endpoint in ['C40','C42']:
            st=key.split('_')[1];sm=owner['consistency'][endpoint][st]
            for n,vv in v.items():
                expected=owner['pv_per_network'][n][endpoint][st]
                verify(vv,[expected[a] for a in names],(n,key))
        else:
            st=key[len(endpoint)+1:];sm=owner['holds'][endpoint][st]
            for n,vv in v.items():
                expected=owner['pv_per_network'][n]['C55'][st] if endpoint=='C55' else owner['recurrent_per_network'][n][st]
                verify(vv,[expected[a] for a in names],(n,key))
        result=rec['summary'][key]
        if ga:
            for j,nm in enumerate(gnms):verify(result['estimates'][j],sm[nm],key+nm)
            for j,nm in enumerate(['dprime_improved','balanced_improved']):match_counts(result['positive'][str(j)],sm[nm],key+nm)
            match_counts(result['lost5_bal'],sm['lost_five_balanced_points'],key+'harm')
        else:
            for j,nm in enumerate(names):
                z=sm[nm];verify(result['estimates'][j],[z['median'],*z['ci95']],key+nm)
                match_counts(len(result['positive'][str(j)]),z['improved'],key+nm)
            match_counts(len(result['lost5_bal']),sm['lost_5_balanced_points'],key+'harm')
    if endpoint=='gain_curve':
        for c in ('55','65','80'):
            for label in ['gain_off','gain_full','intact_off','intact_full']:
                raw=rec['summary']['gain_p'+c+'_'+label+'_absolute']['estimates']
                for j,col in enumerate(gnms):verify(raw[j],owner['summary'][c]['state_medians'][label][col],(c,label,col))
            verify(rec['summary']['gain_p'+c+'_pooled_recovery'],owner['summary'][c]['pooled_recovery'],c+'pool')
    return {'primary_sha256':digest(t),'primary_path':str(t),'numeric_comparisons':len(checks),'maximum_numeric_error':max((q[0] for q in checks),default=0.),'arbitrary_unit_tolerance':1e-10,'numeric_mismatches':[q for q in checks if q[0]>1e-10],'counts_compared':len(counts),'count_mismatches':[q[1] for q in counts if not q[0]],'file_hashes_compared':hashes}
if __name__=='__main__':
    import time,os,sys,traceback
    dest=G/'l4_independent_seq2_recount.json'
    mode=sys.argv[1] if len(sys.argv)>1 else '--readiness'
    if mode=='--readiness':
        print(json.dumps(status(),sort_keys=True));sys.exit(0)
    if mode!='--monitor': raise ValueError('mode')
    names=['gain_p65','gain_hold','gain_curve','C40','C42','C55','C47']
    receipt=json.loads(dest.read_text()) if dest.exists() else {'method_source':str(Path(__file__)),'code_sha256':digest(Path(__file__)),'endpoints':{},'comparisons':{}}
    def commit():
        tmp=dest.with_suffix('.json.tmp');tmp.write_text(json.dumps(receipt,sort_keys=True,indent=1,allow_nan=False)+'\n');os.replace(tmp,dest)
    while True:
        for key in names:
            if key not in receipt['endpoints']:
                out=recount(key)
                if out is None:continue
                receipt['endpoints'][key]=out; commit(); print('raw complete',key,out['checked'],out['manifest_sha256'],flush=True)
            if key not in receipt['comparisons']:
                verdict=compare(receipt['endpoints'][key])
                if verdict is not None:
                    receipt['comparisons'][key]=verdict;commit();print('compared',key,verdict,flush=True)
        if len(receipt['comparisons'])==len(names):break
        time.sleep(120)
