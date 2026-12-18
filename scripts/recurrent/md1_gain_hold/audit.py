"""Validate each replay against the matching saved C47 trials before its card advances."""
import hashlib, json, sys
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
prev=root.parent
ledger=json.loads((prev/'L4_C47_SEQ2.json').read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def same(a,b,k):
    x,y=a[k],b[k]
    if x.dtype.kind in 'fc': return np.array_equal(x,y,equal_nan=True)
    return np.array_equal(x,y)
def audit(n):
    path=root/f'out_c47gk_{n}'
    prior=prev/f'out_seq2rec_{n}'
    side=root/'redir/side'/f'dbs_pvee_c47gk_{n}_97526000.json'
    assert (path/'exit_code.txt').read_text().strip()=='0'
    assert json.loads(side.read_text())['checks']['ALL_HARD_PASS'] is True
    def arm(d,l):
        f=d/f'MW_{n}_{l}.npz'
        if d==prior: assert sha(f)==ledger['raw_sha256'][str(f)]
        return np.load(f,allow_pickle=False)
    keys=('pred','lab','tc','cue','ctxhl','instructed_modality','g','gcell','cnt','md_emitted','field_pfc_mazzoni','field_md_current','curr','stp','resid','winrate','md1c','md2c','lfpe','lfpm','exc','inh')
    matches={}
    with arm(path,'off') as f,arm(path,'md1const') as u,arm(path,'gainhold') as b:
        for label,z in [('off',f),('md1const',u)]:
            with arm(prior,label) as old:
                matches[label]={k:same(z,old,k) for k in keys}
                assert all(matches[label].values()),(n,label,matches[label])
        for k in ['lab','tc','cue','ctxhl','instructed_modality']:
            assert same(f,b,k),(n,k)
        assert np.array_equal(f['lab']//2,f['instructed_modality']) and np.array_equal(f['lab']+1,f['tc'])
        assert len(b['pred'])==256 and set(b['pred'])<=set(range(4))
        for k in ['g','gcell','gp_Emean','gp_Espread']:
            assert same(f,b,k),(n,'gain donor',k)
        assert np.array_equal(b['gainpat'],[0,3280,4,0])
        um,bm=[json.loads(str(v['meta'])) for v in (u,b)]
        for k in ['fault','sev','stim','path','u_mean','q_u','qdev_per_trial','n_trials','seed0']:
            assert um[k]==bm[k],(n,k)
        assert um['stim']=='extra_u' and um['n_trials']==256 and um['seed0']==97526000
        table=Path(um['path']); assert sha(table) in (prior/'hashes.txt').read_text()
        with np.load(table,allow_pickle=False) as t:
            cmd=t['u']
            assert cmd.shape==(820,256) and np.all(cmd==cmd[0]) and np.any(cmd<0) and np.all(cmd<=0)
            mv=float(cmd.min())
            cmdcols=np.where(cmd[0]!=0)[0]
            assert len(cmdcols)==int(um['ncell'][-2]) and sum(um['ncell'][-2:])==cmd.shape[1]
            assert np.array_equal(cmdcols,np.arange(len(cmdcols))) and np.all(cmd[:,cmdcols]==mv)
        if n=='s1001':
            for its,z in [('offself',f),('stimself',u)]:
                with arm(path,its) as ss:
                    matches[its]={k:same(z,ss,k) for k in keys}
                    assert all(matches[its].values()),(its,matches[its])
                    assert np.array_equal(ss['gainpat'],[0,3280,4,0])
        result=dict(network=n,sidecar_hard_checks=True,matches=matches,source_table_sha256=sha(table),
                    net_n_md1=int(len(cmdcols)),table_amplitude=mv,command_abs_charge=um['q_u'],
                    gainhold_counters=b['gainpat'].tolist(),output_hashes={p.name:sha(p) for p in sorted(path.glob('MW_*.npz'))},
                    donor_matches={'g':True,'gcell':True,'gp_Emean':True,'gp_Espread':True})
    out=root/f'{n}_audit.json'
    with out.open('x') as fp: json.dump(result,fp,indent=2)
    print(n,'verified',flush=True)
if __name__=='__main__': audit(sys.argv[1])
