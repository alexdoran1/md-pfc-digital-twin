"""Exact ignored sensory choice from the archived task, evaluated on delivered input."""
import hashlib, json, re, sys
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
code=Path.home()/'remote-work/ZFINAL_20261001/pfc-md/multi_4present_context'
sys.path.insert(0,str(code))
import task
def stimulus(n):
    log=(root/'logs'/f'c47gk_{n}.log').read_text()
    hp_path=Path(re.search(r'PROVENANCE\] wrote (\S+/hp.json) \(eval:rule_switch_audit;',log).group(1))
    hp=json.loads(hp_path.read_text())['hp']
    priorlog=(root.parent/'logs'/f'seq2rec_{n}.log').read_text()
    priorprofile=Path(re.search(r'PROVENANCE\] wrote (\S+/hp.json) \(eval:rule_switch_audit;',priorlog).group(1))
    assert json.loads(priorprofile.read_text())['hp']==hp,(n,'original and new resolved task profiles differ')
    hp.update(cue_uncertainty=1.0,p_coh_mix=None,sparsity_mix=None,sparsity_HL=0.0,reversal=False,p_coh=.65)
    h=hashlib.sha256(); rows=[]; task_sha=hashlib.sha256(Path(task.__file__).read_bytes()).hexdigest()
    assert task_sha.startswith('9f5b267db6bcca7b')
    for s in range(97526000,97526004):
        hp['rng']=np.random.RandomState(s); np.random.seed(s)
        t=task.generate_trials('HL_task',hp,'random',batch_size=64,noise_on=False)
        h.update(np.ascontiguousarray(t.x).tobytes())
        ctx=np.broadcast_to(np.asarray(t.context_HL).reshape(-1),(64,))
        cue=np.broadcast_to(np.asarray(t.strength_cue).reshape(-1),(64,))
        ins=(cue*ctx<=np.broadcast_to(np.asarray(t.strength_0).reshape(-1),(64,))).astype(int)
        stim=t.x[72:77].mean(axis=0)
        v=stim[:,-6:-4]; a=np.abs(stim[:,-4:-2])
        tie=np.where(ins==0,a[:,0]==a[:,1],v[:,0]==v[:,1])
        delivered=np.where(ins==0,2+np.argmax(a,axis=1),np.argmax(v,axis=1))
        target=np.asarray(t.target_choice,dtype=int).reshape(-1)
        rows.append(np.stack([cue,ctx,ins,target,target-1,delivered,tie,np.asarray(t.wrong_ctx_choice,dtype=int)-1]))
    return np.hstack(rows),h.hexdigest(),str(hp_path)
if __name__=='__main__':
    n=sys.argv[1]; m,d,p=stimulus(n)
    raw=np.load(root.parent/f'out_seq2rec_{n}'/f'MW_{n}_off.npz')
    print(d,p,[(k,np.array_equal(v,raw[k])) for v,k in zip(m[:5],['cue','ctxhl','instructed_modality','tc','lab'])],int(m[6].sum()),int((m[5]!=m[7]).sum()))
