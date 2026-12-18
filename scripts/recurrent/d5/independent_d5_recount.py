"""Next-version D5 independent audit. No evaluator import, model run, dose choice or primary-output writes."""
from pathlib import Path
from collections import Counter
import json,os,sys,time,runpy,hashlib,traceback
import numpy as np

G=Path(__file__).resolve().parent
D=G.parent/'l4_d5_c31_extension'
C=runpy.run_path(str(G/'independent_recount_seq2.py'))
digest=C['digest']; M=json.loads((D/'manifest.json').read_text())
assert digest(D/'manifest.json')=='90ee6c8c25bed771c724e345dd9881b5e3f43735a10c4c7f656aeb6daddb2427'
old=M['reuse_16'];new=M['five_paired_extensions'];primary=M['primary_21'];extra=M['four_intact_only']
assert [len(primary),len(old),len(new),len(extra)]==[21,16,5,4] and set(old)|set(new)==set(primary) and not set(extra)&set(primary)
assert set(new)=={'s7','s21','s456','s1002','s1003'} and set(extra)=={'s42','s1004','s1009','s1024'}
dest=G/'l4_d5_recurrent_independent_20261126.json';outfile=D/'D5_RESULTS.json'
taskkeys=['lab','instructed_modality','tc','cue','ctxhl'];metrics=['d','balanced','look','listen'];arms=['off','md1const','intact_off','intact_md1const']
def packed(a,dtype=None):return hashlib.sha256(np.asarray(a,dtype=dtype).tobytes()).hexdigest()
def completed(phase,n):
    ok=[p for p in D.glob(f'out_d5{phase}*_{n}') if (p/'exit_code.txt').is_file() and (p/'exit_code.txt').read_text().strip()=='0']
    assert len(ok)<=1,(phase,n,ok)
    return ok[0] if ok else None
def status():
    return dict(gate=(D/'gate_pass.json').is_file(),gated_cells=sum(completed('gate',n) is not None for n in M['gate']),paired_cells=sum(completed('paired',n) is not None for n in new),intact_only_cells=sum(completed('intact',n) is not None for n in extra),final_primary=outfile.is_file())
def write(data):
    temp=dest.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=1,sort_keys=True,allow_nan=False)+'\n');os.replace(temp,dest)
def go():
    assert status()=={'gate':True,'gated_cells':2,'paired_cells':5,'intact_only_cells':4,'final_primary':True}
    owner=json.loads(outfile.read_text());gate=json.loads((D/'gate_pass.json').read_text());orig=Path(M['source_root'])
    assert owner['manifest_sha256']==gate['manifest_sha256']==digest(D/'manifest.json') and set(gate['cells'])==set(M['gate'])
    assert set(owner['per_network_pairs'])==set(owner['absolute_arm_values_and_paths'])==set(primary) and set(owner['four_intact_fixed_amplitude_individually'])==set(extra)
    paths={};tech={};checks=Counter();mis=[];maxerr=0.;behavior={};effects={};groups={};safety={}
    def agree(k,key,x,y):
        nonlocal maxerr
        checks[k]+=1
        if isinstance(x,(float,np.floating)):
            err=abs(x-float(y));maxerr=max(maxerr,err);same=err<=1e-10
        else:same=x==y
        if not same:mis.append([k,key,x,y])
    def hashed(p):
        p=str(p)
        if p not in paths:paths[p]=digest(Path(p))
        return paths[p]
    def inspect(p,n,arm):
        spec=M['networks'][n]
        with np.load(p,allow_pickle=False) as z:
            m=json.loads(str(z['meta']));assert m['n_trials']==256 and m['seed0']==97661000 and m['net']==n and m['label']==arm
            assert m['fault']==('' if arm.startswith('intact') else 'pyr_synaptic_gain_loss') and m['sev']==(0. if arm.startswith('intact') else float(spec['severity']))
            lab,pred=z['lab'],z['pred'];assert lab.shape==pred.shape==(256,) and np.array_equal(lab//2,z['instructed_modality']) and np.isfinite(m['md_hz'])
            assert packed(lab,np.int64)==M['input_checks']['global_task_label_sha256'] and .0<m['md_hz'] and np.isclose(m['acc'],(lab==pred).mean())
            if arm.endswith('off'):assert m['stim']=='none' and m['path'] is None and m['q_u']==m['u_mean']==0
            else:
                assert m['q_u']>0 and m['stim']=='extra_u'
                with np.load(m['path']) as t:
                    x=t['u'];assert x.dtype==np.float32 and x.shape==(820,256) and np.all(x[:,:128]==spec['applied_float32']) and not np.any(x[:,128:])
            data=C['score4'](pred,lab); rate=z['winrate'].astype(float).mean(0)[1,4:6];assert np.isfinite(rate).all() and (rate>=0).all()
            return dict(values=data.tolist(),delay_MD1=float(rate[0]),delay_MD2=float(rate[1]),pred_sha=packed(pred,np.int64),task_sha={k:packed(z[k]) for k in taskkeys},sha256=hashed(p),path=str(p))
    for n in M['gate']:
        court=completed('gate',n);co=gate['cells'][n];assert co['directory']==str(court)
        for role in arms:
            test=court/f'MW_{n}_{role}.npz';ref=Path(M['choices_and_hashes'][n][role]['path'])
            assert hashed(test)==co['arms'][role]['sha256'] and hashed(ref)==M['choices_and_hashes'][n][role]['sha256']
            with np.load(test) as u,np.load(ref) as v:
                assert set(u.files)==set(v.files)
                for k in u.files:
                    if k!='meta':assert np.array_equal(u[k],v[k],equal_nan=True), (n,role,k)
                um=json.loads(str(u['meta']));vm=json.loads(str(v['meta']))
                for rm in ('path','wall_s'):um.pop(rm,None);vm.pop(rm,None)
                assert um==vm
            assert co['identical_payload_arrays_by_gate_arm'][role]==22
    assert np.median([v['float64_level'] for v in M['parent_fit'].values()])==M['common_intact_amplitude_before_cast']
    for n in primary+extra:
        row=M['networks'][n];assert digest(Path(row['checkpoint']))==row['checkpoint_sha256']
        if n in primary:
            fr=M['parent_fit'][n];assert digest(Path(fr['fit']))==fr['sha256']
            with np.load(fr['fit']) as fit:
                level=-np.mean(abs(fit['u'][:,:128].astype(float)));assert level==fr['float64_level'] and float(np.float32(level))==row['applied_float32']
        else:assert row['float32_hex']==M['common_intact_float32_hex'] and row['applied_float32']==M['common_intact_amplitude_float32']
        files={k:Path(v['path']) for k,v in M['choices_and_hashes'][n].items()}
        if n in new or n in extra:
            folder=completed('paired' if n in new else 'intact',n);true_new=['md1const','intact_md1const'] if n in new else ['intact_off','intact_md1const']
            for k in true_new:files[k]=folder/f'MW_{n}_{k}.npz'
            assert (folder/'extra_u_spec.txt').read_bytes()==Path(row['spec']).read_bytes()
            cmd=(folder/'command.txt').read_text()
            for key in ['MW_SEED0=97661000','MW_GROUPS=pvx','MW_NB=4','MW_NOWRITE=1',str(D/'src/dbs_eval_mechwire.py'),'--B 64']:assert key in cmd
            assert '--mode mechwire' in cmd
        report={}
        for role,p in files.items():
            z=inspect(p,n,role);report[role]=z
            if role in M['choices_and_hashes'][n]:
                ref=M['choices_and_hashes'][n][role];assert ref['sha256']==z['sha256'] and ref['int64_pred_sha256']==z['pred_sha']
            oldown=(owner['absolute_arm_values_and_paths'][n][role] if n in primary else owner['four_intact_fixed_amplitude_individually'][n]['off' if role=='intact_off' else 'treated'])
            agree('raw archive and choices',n+role,z['sha256'],oldown['sha256']);agree('raw archive and choices',n+role+'choices',z['pred_sha'],oldown['choice_sha256'])
            for i,m in enumerate(metrics):agree('per-arm values',n+role+m,z['values'][i],oldown[m])
            for k in ['delay_MD1','delay_MD2']:agree('per-arm rates',n+role+k,z[k],oldown[k])
        assert all(v['task_sha']==report['intact_off']['task_sha'] for v in report.values())
        behavior[n]=report
        def v(role):return np.asarray(report[role]['values'])
        it=v('intact_md1const')-v('intact_off')
        if n in extra:
            safety[n]=dict(treated_minus_off=it.tolist(),lost_at_least_5_balanced_points=bool(it[1]<=-5))
            for i,m in enumerate(metrics):agree('separate four change',n+m,float(it[i]),owner['four_intact_fixed_amplitude_individually'][n]['treated_minus_off'][m])
            agree('separate four harm',n,bool(it[1]<=-5),owner['four_intact_fixed_amplitude_individually'][n]['lost_at_least_5_balanced_points'])
            continue
        lesion=v('md1const')-v('off')
        tx={'lesion_treated_minus_untreated':lesion,'intact_treated_minus_untreated':it,'lesion_benefit_minus_matched_intact_change':lesion-it,'untreated_deficit_intact_minus_lesion':v('intact_off')-v('off'),'residual_intact_untreated_minus_lesion_treated':v('intact_off')-v('md1const')}
        for k,vals in tx.items():
            for i,m in enumerate(metrics):agree('per-network paired contrasts',n+k+m,float(vals[i]),owner['per_network_pairs'][n][k][m])
        effects[n]={k:z.tolist() for k,z in tx.items()}
    bench=json.loads((orig/'MC_SCORE.json').read_text());rosters={'primary_matched_21':primary,'original_16':old,'original_predeclared12':[n for n in old if n not in bench['fit_raised']]}
    for name,ns in rosters.items():
        group={};ref=owner[name];agree('group sizes',name,len(ns),ref['n'])
        for term in next(iter(effects.values())):
            mat=[effects[n][term] for n in ns];st=C['allstats'](mat,ns);group[term]=st
            for i,m in enumerate(metrics):
                for j,val in enumerate(st['estimates'][i]):agree('median / interval endpoints',name+term+m+str(j),val,ref['median_and_percentile95'][term][m][j])
                if term in ref['positive_counts']:
                    a=st['positive'][str(i)];b=ref['positive_counts'][term][m];agree('strictly positive count',name+term+m,len(a),b['strictly_positive_n']);agree('strictly positive identities',name+term+m,a,b['strictly_positive_ids'])
        ls=group['intact_treated_minus_untreated']['lost5_bal'];agree('harm lists',name,len(ls),ref['intact_loss_ge5_balanced_points_n']);agree('harm lists',name,ls,ref['intact_loss_ge5_ids'])
        ben=group['lesion_treated_minus_untreated']['estimates'][0];cost=group['intact_treated_minus_untreated']['estimates'][0]
        bars={'benefit_lower95_positive':ben[1]>0,'median_reaches_half_of_0p862':ben[0]>=.431,'intact_median_at_least_minus0p30':cost[0]>=-.30,'intact_interval_excludes_zero':cost[2]<0 or cost[1]>0}
        for k,x in bars.items():agree('original decision bars',name+k,x,ref['C31_bars'][k])
        group['rate_percent_change']={k:float(np.median([100*(behavior[n]['md1const'][k]/behavior[n]['off'][k]-1) for n in ns])) for k in ['delay_MD1','delay_MD2']}
        for k,vv in group['rate_percent_change'].items():agree('relative MD rates',name+k,vv,ref['C31_bars']['median_lesion_delay_rate_percent_change'][k])
        groups[name]=group
    assert len(paths)==100 and len(behavior)==25
    sha=hashlib.sha256(''.join(f'{f} {v}\n' for f,v in sorted(paths.items())).encode()).hexdigest()
    write({'complete':True,'seed_range':[97661000,97661003],'mask':'all 256, grouped by actual look/listen in each matched network','units':['dprime','balanced_accuracy_points','look_accuracy_points','listen_accuracy_points'],'primary_sha256':digest(outfile),'primary_path':str(outfile),'manifest_sha256':digest(D/'manifest.json'),'gate_sha256':digest(D/'gate_pass.json'),'independent_script_sha256':digest(Path(__file__)),'independent_C74_scorer_sha256':digest(G/'independent_recount_seq2.py'),'checks':dict(checks),'mismatch_count':len(mis),'mismatches':mis,'max_error':maxerr,'raw_sha256':paths,'raw_manifest_sha256':sha,'all_arm_values':behavior,'paired_21_contrasts':effects,'independent_group_results':groups,'extra_4_common_dose_individual_safety':safety,'common_float32_dose':M['common_intact_amplitude_float32'],'separate_primary_and_extra':True})
    print('DONE',dest,digest(dest),sha,len(mis),flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['--readiness']:print(json.dumps(status()));sys.exit(0)
    assert sys.argv[1:]==['--watch'] and not dest.exists()
    while not outfile.exists() or not (D/'gate_pass.json').is_file():time.sleep(35)
    try:go()
    except Exception:
        write({'complete':False,'status':status(),'exception':traceback.format_exc()})
        raise
