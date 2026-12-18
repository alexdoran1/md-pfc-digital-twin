from pathlib import Path
import hashlib, json, sys
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,'/var/tmp/alexdoran_pvee_20261124/scorer')
from canon_verdict import b16_sdt
plan=json.loads((root/'plan.json').read_text())
arms=('sham','single','five5','four5','five10','four10')
phases=np.arange(256)%3
old=root.parent/'out_f1_s1001/MW_s1001_sham.npz'
task=('lab','tc','ctxhl','cue','instructed_modality')
with np.load(old) as z:
    reference={k:z[k] for k in z.files if k not in ('meta','route','batch_trajectory_sha1')}
lab=reference['lab']; pred={a:np.full(256,-1,int) for a in arms}
net={a:np.zeros((256,2)) for a in arms}
capture={}; fields=('PV_to_E_magnitude','MD1_to_PV','PV_spikes','MD1_spikes','MD2_spikes')
provenance={}
for phase in range(3):
    d=root/f'out_lee26ph{phase}_s1001'
    assert (d/'exit_code.txt').read_text().strip()=='0'
    idx=phases==phase
    for a in arms:
        file=d/f'MW_s1001_{a}.npz'
        with np.load(file,allow_pickle=False) as z:
            assert all(np.array_equal(z[k],reference[k],equal_nan=True) for k in task)
            meta=json.loads(str(z['meta']));assert meta['seed0']==plan['seed'] and meta['n_trials']==256 and meta['sev']==plan['ee'] and meta['stim_unfiltered']
            if a=='sham':
                for k,value in reference.items():
                    val=z[k]
                    assert np.array_equal(val,value,equal_nan=True) if val.dtype.kind in 'fc' else np.array_equal(val,value),k
            else:
                assert meta['clipped_fraction_ub']==0
                table=np.load(meta['path'])['u']
                assert np.array_equal(table,np.broadcast_to(table[:,:1],table.shape))
                offsets={'single':[0],'five5':list(range(0,401,100)),'four5':list(range(100,401,100)),'five10':list(range(0,201,50)),'four10':list(range(50,201,50))}[a]
                waveform=np.isin((phase*820+np.arange(820)-470)%615,[(-k)%615 for k in offsets])*np.float32(plan['pulse_amplitude'])
                assert np.array_equal(waveform,table[:,0])
            pred[a][idx]=z['pred'][idx]
            currents=z['curr']; pv=-currents[:,:,0,1]
            assert np.min(pv)>=0
            net[a][idx,0]=pv[idx].mean(axis=1,dtype=np.float64)
            net[a][idx,1]=z['g'][idx].mean(axis=1,dtype=np.float64)
            if phase==0:
                counts=z['cnt'].astype('float64')
                capture[a]=np.stack([pv[:,430:505],currents[:,430:505,1,4],counts[:,430:505,1]/68,counts[:,430:505,4]/128,counts[:,430:505,5]/128],2)
            provenance[f'{phase}_{a}']=dict(archive=file.name,wall_s=meta['wall_s'],n_inputs=meta['n_trials'])
def point(pred,idx):
    y=lab[idx];p=pred[idx]
    rule=[100*float(np.mean(p[y//2==r]==y[y//2==r])) for r in (0,1)]
    return dict(by_rule=rule,balanced=float(np.mean(rule)),dprime=float(b16_sdt(p,y)[0]),correct=int(np.sum(p==y)))
out=dict(reference_arrays_exact_each_phase=len(reference),phase_assignment=np.bincount(phases).tolist(),eval={},physiology={},archives=provenance)
idx=np.arange(128,256);rng=np.random.default_rng(260)
resample=rng.integers(0,256,(5000,256))
weights=np.stack([np.bincount(x,minlength=256) for x in resample])/256.
def ci(v):return np.quantile(v,[.025,.975]).tolist()
for a in arms:
    out['eval'][a]=point(pred[a],idx)
    values=net[a][idx]
    out['eval'][a].update(pv_magnitude=float(values[:,0].mean()),gain=float(values[:,1].mean()),pv_delta=float(np.mean(values[:,0]-net['sham'][idx,0])),gain_delta=float(np.mean(values[:,1]-net['sham'][idx,1])))
for a,b in [('single','sham'),('five5','four5'),('five10','four10')]:
    v=capture[a]-capture[b]
    assert np.max(np.abs(v[:,:40]))==0,(a,'identical pre-pulse histories')
    v=v[:,40:]
    vals={}
    for j,name in enumerate(fields):
        x=v[:,:,j]
        wave=x.mean(axis=0)
        boot=weights@x
        band=float(np.quantile(np.max(np.abs(boot-wave),axis=1),.95))
        vals[name]=dict(peak=float(wave.max()),peak_simultaneous_low=float(wave.max()-band),peak_offset_ms=int(wave.argmax()*2),mean=float(wave.mean()),mean_ci=ci(boot.mean(axis=1)),wave=wave.tolist())
    out['physiology'][a]=vals
    if a!='single':
        vals['PV_to_E_magnitude']['peak_ratio_to_isolated']=vals['PV_to_E_magnitude']['peak']/out['physiology']['single']['PV_to_E_magnitude']['peak']
for a in ('five5','five10'):
    p=out['eval'][a];base=out['eval']['sham']
    p['balanced_delta']=p['balanced']-base['balanced'];p['dprime_delta']=p['dprime']-base['dprime']
    diff=((pred[a]==lab).astype(float)-(pred['sham']==lab))
    boot=np.zeros(5000)
    for r in (0,1):
        ids=idx[lab[idx]//2==r]
        boot+=50*diff[rng.choice(ids,(5000,len(ids)))].mean(axis=1)
    p['balanced_delta_trial_ci']=ci(boot);p['changed_choices_heldout']=int((pred[a][idx]!=pred['sham'][idx]).sum())
(root/'result.json').write_text(json.dumps(out,indent=2))
print(json.dumps({k:out['eval'][k] for k in ('sham','five5','five10')}))
for a,v in out['physiology'].items():print(a,{k:round(v['PV_to_E_magnitude'][k],5) for k in ('peak','peak_simultaneous_low','mean')},'MD1peak',v['MD1_spikes']['peak'])
