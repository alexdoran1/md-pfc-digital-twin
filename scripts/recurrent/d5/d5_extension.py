"""C31 extension on frozen checkpoints. Original evaluator handles every cell; this file verifies & scores."""
import argparse
import ast
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import numpy as np

R=Path(__file__).resolve().parent
M=json.loads((R/'manifest.json').read_text())
SEED=M['seed0']
ROOT=Path(M['source_root'])
ORIGINAL_SCORE=Path('/var/tmp/score_mc_workpc.py')
CANON=Path('/var/tmp/alexdoran_b13_20261124/score/canon_verdict.py')

def digest(path):
    with open(path,'rb') as f:
        h=sha256()
        for chunk in iter(lambda:f.read(4*1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def original_function(source,name):
    tree=ast.parse(source.read_text())
    fn=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name==name)
    scope={'np':np}
    exec(compile(ast.Module([fn],type_ignores=[]),str(source),'exec'),scope)
    return scope[name]

def verify_inputs():
    assert digest(__file__)==M['runner_sha256']
    for source,h in M['sources'].items():assert digest(source)==h,source
    for n,r in M['networks'].items():
        for key in ('checkpoint','table','spec'):
            if key in r:assert digest(r[key])==r[key+'_sha256'],(n,key)
    for n,roles in M['choices_and_hashes'].items():
        for k,row in roles.items():assert digest(row['path'])==row['sha256'],(n,k)
    for n,row in M['parent_fit'].items():assert digest(row['fit'])==row['sha256'] and digest(row['md1_only_input'])==row['md1_only_sha256'],n
    return M['input_checks']

def write_json(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
    temp.replace(path)

def arm_data(path,n,arm):
    with np.load(path,allow_pickle=False) as a:
        meta=json.loads(str(a['meta']));lab,pred=a['lab'].astype(int),a['pred'].astype(int)
        assert lab.shape==pred.shape==(256,) and np.all(np.isin(pred,np.arange(4)))
        assert meta['n_trials']==256 and meta['seed0']==SEED and meta['window']==[420,720] and meta['net']==n and meta['label']==arm
        assert sha256(lab.tobytes()).hexdigest()==M['input_checks']['global_task_label_sha256']
        assert np.array_equal(lab//2,a['instructed_modality']) and np.isfinite(meta['md_hz']) and meta['md_hz']>0
        assert meta['fault']==('' if arm.startswith('intact') else 'pyr_synaptic_gain_loss') and meta['sev']==(0 if arm.startswith('intact') else float(M['networks'][n]['severity']))
        if arm.endswith('off'):assert meta['stim']=='none' and meta['q_u']==meta['u_mean']==0 and meta['path'] is None
        else:
            assert meta['stim']=='extra_u' and meta['q_u']>0 and np.isclose(meta['u_mean'],M['networks'][n]['applied_float32']/2,rtol=1e-5)
            with np.load(meta['path']) as t:
                table=t['u'];assert np.all(table[:,:128]==M['networks'][n]['applied_float32']) and np.count_nonzero(table[:,128:])==0 and table.shape==(820,256)
        rates=a['winrate'].astype(float); assert rates.shape==(256,4,6) and np.isfinite(rates).all() and rates.min()>=0
        assert np.isclose(meta['acc'],(lab==pred).mean()) and np.array_equal(a['instructed_modality'],lab//2)
        task={k:sha256(a[k].tobytes()).hexdigest() for k in ('lab','instructed_modality','tc','cue','ctxhl')}
        pc=[100*float((pred[lab//2==j]==lab[lab//2==j]).mean()) for j in (0,1)]
        d,_=sdt(pred,lab)
        return dict(d=float(d),balanced=sum(pc)/2,look=pc[0],listen=pc[1],delay_MD1=float(rates.mean(0)[1,4]),delay_MD2=float(rates.mean(0)[1,5]),task=task,choice_sha256=sha256(pred.tobytes()).hexdigest(),path=str(path),sha256=digest(path))

def comparison_archive(new,old):
    with np.load(new,allow_pickle=False) as a,np.load(old,allow_pickle=False) as b:
        assert set(a.files)==set(b.files)
        for key in a.files:
            if key!='meta':assert np.array_equal(a[key],b[key],equal_nan=True),(new,key)
        x,y=[json.loads(str(z['meta'])) for z in (a,b)]
        for key in ('path','wall_s'):x.pop(key,None);y.pop(key,None)
        assert x==y,(new,'metadata')
        return len(a.files)-1

def free_gpu(gpu):
    assert socket.gethostname().split('.')[0].lower()=='sage1' and gpu in (0,1)
    lines=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True).splitlines()
    uuids={int(a.strip()):b.strip() for a,b in (l.split(',') for l in lines)}
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True).splitlines()
    assert gpu in uuids and all(l.split(',')[0].strip()!=uuids[gpu] for l in apps),f'card {gpu} occupied'

def cell(n,phase,gpu,core):
    rr=M['networks'][n];assert rr['phase']==phase
    # A stopped or failed attempt keeps its audit trail. Only successful, validated cells may be reused.
    for attempt in range(1,100):
        tag=f'd5{phase}{attempt}';folder=R/f'out_{tag}_{n}'
        if not folder.exists():break
        rc=folder/'exit_code.txt'
        if rc.exists() and rc.read_text().strip()=='0':break
        if not rc.exists():raise RuntimeError(f'Unfinished attempt requires owner check: {folder}')
    else:raise RuntimeError('No available attempt')
    if not folder.exists():
        free_gpu(gpu)
        env={k:v for k,v in os.environ.items() if not k.startswith(('MW_','RF_','DBS_','CUDA_','MD_','DISEASE_')) and k not in ('PYTHONPATH','PYTHONOPTIMIZE')}
        env['PYTHONDONTWRITEBYTECODE']='1'
        subprocess.run(['bash',str(R/'src/sepctl_cell.sh'),n,tag,str(SEED),'4',rr['checkpoint'],rr['outer_loader_severity'],str(gpu),str(core),str(R),str(R/'redir'),rr['spec']],env=env,check=True)
    assert (folder/'exit_code.txt').read_text().strip()=='0'
    cmd=(folder/'command.txt').read_text()
    for term in (str(R/'src/dbs_eval_mechwire.py'),'MW_GROUPS=pvx','MW_NB=4','MW_NOWRITE=1','MW_W0=420','MW_W1=720',f'MW_SEED0={SEED}','--checks 1','--B 64','--npz_lite 1','nice -n 10'):assert term in cmd,(n,term)
    assert (folder/'extra_u_spec.txt').read_bytes()==Path(rr['spec']).read_bytes()
    arms={k:arm_data(folder/f'MW_{n}_{k}.npz',n,k) for k in rr['arms']}
    for k,row in M['choices_and_hashes'][n].items():
        if k.endswith('off') and k not in arms:arms[k]=arm_data(Path(row['path']),n,k)
    assert all(a['task']==next(iter(arms.values()))['task'] for a in arms.values()),n
    fingerprints={}
    if phase=='gate':
        for k,ar in arms.items():fingerprints[k]=comparison_archive(ar['path'],M['choices_and_hashes'][n][k]['path'])
        for prefix in ('','intact_'):assert arms[prefix+'md1const']['delay_MD1']<arms[prefix+'off']['delay_MD1']
    return {'directory':str(folder),'command_sha256':digest(folder/'command.txt'),'arms':arms,'identical_payload_arrays_by_gate_arm':fingerprints}

def score(paired,extra):
    keys=('d','balanced','look','listen'); per={}
    for n,arms in paired.items():
        assert len(arms)==4 and all(a['task']==arms['off']['task'] for a in arms.values())
        delta=lambda first,second:{k:arms[first][k]-arms[second][k] for k in keys}
        per[n]={'lesion_treated_minus_untreated':delta('md1const','off'),'intact_treated_minus_untreated':delta('intact_md1const','intact_off'),'untreated_deficit_intact_minus_lesion':delta('intact_off','off'),'residual_intact_untreated_minus_lesion_treated':delta('intact_off','md1const')}
        per[n]['lesion_benefit_minus_matched_intact_change']={k:per[n]['lesion_treated_minus_untreated'][k]-per[n]['intact_treated_minus_untreated'][k] for k in keys}
    bench=json.loads((ROOT/'MC_SCORE.json').read_text())
    for row in bench['rows']:
        v=per[row['net']]
        for old,g,k in [('gain','lesion_treated_minus_untreated','d'),('bal','lesion_treated_minus_untreated','balanced'),('ichg','intact_treated_minus_untreated','d'),('ibal','intact_treated_minus_untreated','balanced')]:assert abs(row[old]-v[g][k])<1e-12
    def group(ns):
        summary={g:{k:boot([per[n][g][k] for n in ns]) for k in keys} for g in next(iter(per.values()))}
        hist={}
        for g in ('lesion_treated_minus_untreated','intact_treated_minus_untreated'):
            hist[g]={k:{'strictly_positive_n':sum(per[n][g][k]>0 for n in ns),'strictly_positive_ids':[n for n in ns if per[n][g][k]>0]} for k in keys}
        loss=[n for n in ns if per[n]['intact_treated_minus_untreated']['balanced']<=-5]
        rel={pop:float(np.median([100*(paired[n]['md1const'][pop]/paired[n]['off'][pop]-1) for n in ns])) for pop in ('delay_MD1','delay_MD2')}
        cost=summary['intact_treated_minus_untreated']['d'];benefit=summary['lesion_treated_minus_untreated']['d']
        return {'n':len(ns),'median_and_percentile95':summary,'positive_counts':hist,'intact_loss_ge5_balanced_points_n':len(loss),'intact_loss_ge5_ids':loss,'C31_bars':{'benefit_lower95_positive':bool(benefit[1]>0),'median_reaches_half_of_0p862':bool(benefit[0]>=0.431),'intact_median_at_least_minus0p30':bool(cost[0]>=-.30),'intact_interval_excludes_zero':bool(cost[1]>0 or cost[2]<0),'paired_reference_intact_change_d':-.740,'median_lesion_delay_rate_percent_change':rel}}
    four={n:{'off':a['intact_off'],'treated':a['intact_md1const'],'treated_minus_off':{k:a['intact_md1const'][k]-a['intact_off'][k] for k in keys},'lost_at_least_5_balanced_points':a['intact_md1const']['balanced']-a['intact_off']['balanced']<=-5} for n,a in extra.items()}
    return {'primary_matched_21':group(M['primary_21']),'original_16':group(M['reuse_16']),'original_predeclared12':group([n for n in M['reuse_16'] if n not in bench['fit_raised']]),'per_network_pairs':per,'absolute_arm_values_and_paths':paired,'four_intact_fixed_amplitude_individually':four,'manifest_sha256':digest(R/'manifest.json')}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('check','gate','roster'));p.add_argument('--card',type=int);p.add_argument('--core',type=int);p.add_argument('--released-after-d4',action='store_true');a=p.parse_args()
    assert sys.flags.optimize==0
    if a.action!='check' and not(a.released_after_d4 and a.card in (0,1) and a.core in os.sched_getaffinity(0)):p.error('Named free workpc card and core require coordinator release after D4')
    print(json.dumps(verify_inputs()),flush=True)
    if a.action=='check':sys.exit(0)
    sdt=original_function(CANON,'b16_sdt');boot=original_function(ORIGINAL_SCORE,'boot')
    with (R/'dispatch.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.action=='gate':
            cells={n:cell(n,'gate',a.card,a.core) for n in M['gate']}
            write_json(R/'gate_pass.json',{'manifest_sha256':digest(R/'manifest.json'),'controller_sha256':digest(__file__),'cells':cells})
        else:
            prior=json.loads((R/'gate_pass.json').read_text());assert prior['manifest_sha256']==digest(R/'manifest.json') and prior['controller_sha256']==digest(__file__)
            assert set(prior['cells'])==set(M['gate'])
            for n,v in prior['cells'].items():
                for k,ar in v['arms'].items():assert digest(ar['path'])==ar['sha256'] and v['identical_payload_arrays_by_gate_arm'][k]>0
            data={n:{k:arm_data(Path(z['path']),n,k) for k,z in M['choices_and_hashes'][n].items()} for n in M['reuse_16']}
            for n in M['five_paired_extensions']:data[n]=cell(n,'paired',a.card,a.core)['arms']
            extra={n:cell(n,'intact',a.card,a.core)['arms'] for n in M['four_intact_only']}
            write_json(R/'D5_RESULTS.json',score(data,extra))
