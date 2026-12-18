"""Score lane-4 trial replication against the immutable earlier settings."""
from pathlib import Path
import hashlib, json, sys
import numpy as np
root=Path(__file__).resolve().parent
inputs=root/'inputs'
sys.path.insert(0,str(inputs))
from canon_verdict import b16_sdt, _b16_boot
pvs={n:(dose,one) for n,dose,one in (l.split() for l in (inputs/'roster_doses.txt').read_text().splitlines())}
release=json.loads((inputs/'REL_ROSTER_20261125.json').read_text())['primary_pick']['picked']
rec=sorted(p.stem[3:] for p in Path('/var/tmp/alexdoran_pvhold_20261125/specs').glob('ph_s*.txt'))
pairkeys=('lab','tc','cue','ctxhl','instructed_modality')
metrics=('dprime','balanced_points','look_points','listen_points')
seed=97526000
full=slice(None)
held=slice(128,256)
rawhash={}
def arm(folder,n,label):
    file=folder/f'MW_{n}_{label}.npz'
    if file not in rawhash:rawhash[file]=hashlib.sha256(file.read_bytes()).hexdigest()
    return np.load(file,allow_pickle=False)
def equals(a,b,keys):
    for k in keys:
        assert np.array_equal(a[k],b[k]),(a.zip.filename,b.zip.filename,k)
def identity(a,b):
    keys=(set(a.files)&set(b.files))-{'meta','route','gp_Emean','gp_Espread','gp_devcorr','gainpat'}
    for k in keys:
        x,y=a[k],b[k]
        same=np.array_equal(x,y,equal_nan=True) if x.dtype.kind in 'fc' else np.array_equal(x,y)
        assert same,(a.zip.filename,b.zip.filename,k)
    return len(keys)
def health(z):
    m=json.loads(str(z['meta']))
    assert m['seed0']==seed and m['n_trials']==256 and np.isfinite(m['md_hz']) and m['md_hz']>0 and np.isfinite(z['cnt']).all()
    assert len(z['pred'])==256 and set(z['pred'])<=set(range(4)) and set(z['lab'])==set(range(4))
    return m['md_hz']
def sidecar(folder,net):
    assert (folder/'exit_code.txt').read_text().strip()=='0',folder
    if folder.name.startswith('out_seq2rec_'):
        f=root/'redir'/'side'/f'dbs_pvee_seq2rec_{net}_{seed}.json'
    else:f=next((folder/'dbs_write').glob('*.json'))
    d=json.loads(f.read_text());assert d['checks']['ALL_HARD_PASS'] is True,f
def values(z,mask):
    labels=z['lab'][mask]; pred=z['pred'][mask]; scores=[100*np.mean(pred[labels//2==k]==labels[labels//2==k]) for k in [0,1]]
    return np.array([b16_sdt(pred,labels)[0],np.mean(scores),*scores])
def kv(a): return dict(zip(metrics,map(float,a)))
def recurrent(n,gate=False):
    path=root/f'out_seq2rec_{n}';sidecar(path,n)
    with arm(path,n,'off') as f,arm(path,n,'md1const') as u,arm(path,n,'hold') as b:
        equals(f,u,pairkeys); equals(f,b,pairkeys)
        r=[float(x) for x in b['route']]; assert r[2]==2*256*820*819 and r[0]>0
        mz=[health(x) for x in (f,u,b)]
        if gate:
            audit={'md_hz_F_U_B':mz,'route_counter':r}
            for label,d in [('offself',f),('md1self',u)]:
                with arm(path,n,label) as v:
                    audit[label+'_matching_arrays']=identity(d,v)
                    assert v['route'][0]==v['route'][1]==0 and v['route'][2]==r[2]
            assert mz[1]<mz[0] and mz[2]<mz[0]
            return audit
        return holds(values(f,full),values(u,full),values(b,full))
def holds(f,u,b):
    return {'U-F':kv(u-f),'U-B':kv(u-b),'B-F':kv(b-f),'half_excess':kv((u-b)-.5*(u-f))}
def pv(n,gate=False):
    raw,one=pvs[n];g='G'+raw.replace('.','p') if float(raw)>0 else 'W';h='H'+raw.replace('.','p') if float(raw)>0 else 'W'
    r=release[n]
    ph=root/f'held_{n}_pv_output_hypo';pr=root/f'release_{n}_pv_output_hypo';hr=root/f'release_{n}_healthy'
    for d in [ph,pr,hr]:sidecar(d,n)
    from contextlib import ExitStack
    with ExitStack() as stack:
        get=lambda d,l:stack.enter_context(arm(d,n,l))
        f,u,b,rf,ru,rg,hf,hg,hrl=[get(d,l) for d,l in [(ph,'W'),(ph,g),(ph,h),(pr,'W'),(pr,r),(pr,g),(hr,'W'),(hr,g),(hr,r)]]
        for z in [u,b,rf,ru,rg,hf,hg,hrl]: equals(f,z,pairkeys);health(z)
        identity(f,rf);identity(u,rg); equals(b,f,['g','gcell'])
        if g!='W':assert np.array_equal(b['gainpat'],[0.,3280.,4.,0.])
        if gate:
            gz,rzero=get(ph,'Z'),get(pr,'Z'); a=identity(f,gz);b0=identity(rf,rzero)
            smallg=get(pr,'G'+format(float(one)/2,'.6g').replace('.','p'));smallr=get(pr,'R0p25')
            low_hz=[health(x) for x in [rf,smallg,smallr]]
            assert max(low_hz[1:])<low_hz[0],(n,low_hz)
            selfaid={}
            for mode,orig,sw in [('selfoff','W','SW'),('selfon',g,'ST')]:
                sp=root/f'{mode}_{n}_pv_output_hypo';sidecar(sp,n);origz=get(sp,orig);holdz=get(sp,sw);selfaid[mode]=identity(origz,holdz)
            zd=root/f'release_zero_{n}';sidecar(zd,n)
            zfree,zrel=get(zd,'W'),get(zd,'R0');health(zrel);zcount=identity(zfree,zrel)
            return {'W_equals_R0_arrays':zcount,'W_equals_Z_arrays':[a,b0],'parent_mode_unchanged_arrays':[identity(f,rf),identity(u,rg)],'md_hz_off_lowG_lowR':low_hz,'self_matching_arrays':selfaid,'gain_hold_calls':b['gainpat'].tolist()}
        fv,uv,bv,rv,hv,hgv,hrv=[values(x,held) for x in [f,u,b,ru,hf,hg,hrl]]
        return {'C40_dose':float(raw),'C40_x':min([0,.5,1,2,3],key=lambda k:abs(k-float(raw)/float(one))),'C42_x': 0 if r=='W' else float(r[1:].replace('p','.')),'C40':{'lesion':kv(uv-fv),'intact':kv(hgv-hv)},'C42':{'lesion':kv(rv-fv),'intact':kv(hrv-hv)},'C55':holds(fv,uv,bv)}
def stats(arr):
    v=np.asarray(arr,float); med,ci=_b16_boot(v)
    return dict(n=len(v),median=med,ci95=ci,improved=int((v>0).sum()),zero=int((v==0).sum()),declined=int((v<0).sum()))
def report(rows):
    return {k:stats([r[k] for r in rows]) for k in metrics} | {'lost_5_balanced_points':sum(r['balanced_points']<=-5 for r in rows)}
def main(mode):
    if mode=='gate':
        output={'recurrent':{n:recurrent(n,True) for n in ['s1001','s1010']},'pv':{n:pv(n,True) for n in ['s1001','s1004']}};fn='gate_pass.json'
    elif mode=='score':
        assert (root/'gate_pass.json').exists()
        per={n:pv(n) for n in sorted(pvs)};rp={n:recurrent(n) for n in rec}
        con={k:{st:report([v[k][st] for v in per.values()]) for st in ['lesion','intact']} for k in ['C40','C42']}
        sub={k:{str(x):{st:report([v[k][st] for v in per.values() if v[k+'_x']==x]) for st in ['lesion','intact']} for x in sorted(set(v[k+'_x'] for v in per.values()))} for k in ['C40','C42']}
        hh={k:{q:report([v[q] for v in rows]) for q in ['U-F','U-B','B-F','half_excess']} for k,rows in [('C55',[v['C55'] for v in per.values()]),('C47',list(rp.values()))]}
        output=dict(consistency=con,by_previously_assigned_dose=sub,holds=hh,pv_per_network=per,recurrent_per_network=rp);fn='L4_PV_RECURRENT_SEQ2.json'
    else:raise ValueError(mode)
    src=[q for q in inputs.iterdir() if q.is_file()]
    prev=Path('/var/tmp/alexdoran_pvhold_20261125')
    src.extend([prev/'sepctl_cell.sh',prev/'roster_ph.txt'])
    src.extend(prev.joinpath('specs').glob('*_s*.txt'))
    src.extend(Path.home().joinpath('b12_b15_20261123',t,'SHA256SUMS.txt') for t in ('mdgain_source_20261125','mdrel_source_20261125'))
    output['inputs_sha256']={str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in sorted(src)}
    output['freeze']='CODEX_L4_SEQ2_PINS_20261126';output['batch_seeds']=list(range(seed,seed+4))
    output['trial_masks_0_based']={'C40_C42_C55':[128,256],'C47':[0,256]}
    output.update(seed0=seed,scorer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),driver_sha256=hashlib.sha256((root/'run_seq2.py').read_bytes()).hexdigest(),raw_sha256={str(k):v for k,v in rawhash.items()})
    dest=root/fn
    with dest.open('x') as fp:json.dump(output,fp,indent=2,allow_nan=False)
    print(str(dest),len(rawhash))
if __name__=='__main__':main(sys.argv[1])
