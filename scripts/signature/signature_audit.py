"""Offline Paper 1 recording read, defined in CODEX_CONTACT_SIGNATURE_PINS_20261126."""
from pathlib import Path
import hashlib,json,os,sys
import numpy as np
from scipy.special import softmax
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import roc_auc_score
base=Path(os.environ.get('PAPER1_SIGNATURE_INPUTS', Path(__file__).resolve().parent))
fs=500; T=1600
bands=((1,60),(1,8),(13,60))
def spectrum(rows):
 n=rows.shape[-1]; w=np.hanning(n)
 return np.fft.rfft((rows-rows.mean(axis=-1,keepdims=True))*w,axis=-1)
def integrals(spec,n):
 f=np.fft.rfftfreq(n,1/fs)
 return np.stack([spec[...,((f>=a)&(f<b))].sum(-1) for a,b in bands],axis=-1)
def energy(w):
 n=w.shape[-1];return integrals(abs(spectrum(w))**2,n)
def windows(a):
 n=len(a)//T;return a[:n*T].reshape(n,T,-1).transpose(0,2,1)
def features(a):
 pow=energy(windows(a));return np.stack([np.log(pow[...,0]),np.log(pow[...,2]/pow[...,1])],axis=-1)
def boot(a):
 v=np.asarray(a,float);assert np.isfinite(v).all()
 idx=np.random.default_rng(0).integers(len(v),size=(10000,len(v)))
 return np.r_[np.median(v,axis=0)[None,...],np.percentile(np.median(v[idx],axis=1),[2.5,97.5],axis=0)].tolist()
def classify(train,test,baseline,cols):
 xs=[];ys=[]
 for r in train:
  sel=r['pure'];x=r['var']['clean']-r['ref'];xs.append(x[sel][...,cols].reshape(-1,len(cols)));ys.extend(np.repeat(r['y'][sel],x.shape[1]))
 lda=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto',priors=[.25]*4).fit(np.concatenate(xs),ys); assert np.array_equal(lda.classes_,range(4))
 outcomes={};sel=test['y']>=0;lab=test['y'][sel]
 for variant,x in test['var'].items():
  v=(x[sel]-baseline)[...,cols];nt,lanes,_=v.shape
  scores=lda.decision_function(v.reshape(-1,len(cols))); prob=softmax(scores,axis=1);state=np.repeat(lab,lanes)
  action=np.where(prob[:,1]>=.8,1,np.where(prob[:,2]>=.8,2,0));pred=scores.argmax(axis=1);mask=np.isin(state,[1,3])
  conf=np.array([[np.mean(pred[state==k]==j) for j in range(4)] for k in range(4)])
  rates=np.array([[np.mean(action[state==k]==j) for j in (0,1,2)] for k in range(4)])
  lat={}
  for k in (1,2):
   q=action.reshape(nt,lanes)[lab==k]==k;e=(test['ends'][sel][lab==k]+1-test['onsets'][k])/fs; hit=q.any(axis=0)
   lat[str(k)]=[float(np.median(e[q[:,hit].argmax(axis=0)])) if np.any(hit) else None,int(hit.sum()),lanes]
  outcomes[variant]=dict(auc=float(roc_auc_score(state[mask]==1,(scores[:,1]-scores[:,3])[mask])),recall=np.diag(conf).tolist(),confusion=conf.tolist(),actions=rates.tolist(),latency=lat)
 return outcomes
def held(kind):
 if kind=='gain':
  dirs=sorted([*base.glob('hold_pilot_s*'),*base.glob('hold_roster_s*')]);arms=['F','U','B'];assert len(dirs)==23
 else:
  r=Path('/var/tmp/alexdoran_pvhold_20261125');manifest=json.loads((r/'PH_SCORE.json').read_text());dirs=[r/f"out_{i['stage']}_{i['net']}" for i in manifest];arms=['off','md1const','hold'];assert len(set(dirs))==len(dirs)==16
 records={}
 for d in dirs:
  n=d.name.split('_')[-1];vals=[]
  for a in arms:
   with np.load(d/f'MW_{n}_{a}.npz') as z:
    if a==arms[0]:refs=[z[k].copy() for k in ('lab','tc','instructed_modality')]
    else:assert all(np.array_equal(z[k],v) for k,v in zip(('lab','tc','instructed_modality'),refs))
    sys.path.insert(0,str(Path.home()/'fig4_loopread_20261119'));from interaction_measures_pinned_20261119 import mazzoni_causal_field
    field=mazzoni_causal_field(z['exc'].T,z['inh'].T).T[:,23:];assert field.shape==(256,277)
    orig=None
    if 'field_pfc_mazzoni' in z: orig=z['field_pfc_mazzoni'][:,23:]
    elif a in ('F','U'):
     ref,=base.glob(f'abs130_*_{n}_gain_half/MW_{n}_{"off" if a=="F" else "cue"}.npz')
     with np.load(ref) as refz:
      assert np.array_equal(z['exc'],refz['exc']) and np.array_equal(z['inh'],refz['inh']),(n,a,'archive currents')
      orig=refz['field_pfc_mazzoni'][:,23:]
    if orig is not None:assert np.max(abs(orig-field))/np.max(abs(orig))<1e-5,(n,a,'field')
    pow=energy(field);vals.append(np.median(pow[:,[0,2]],axis=0))
  vals=np.array(vals);records[n]=dict(values=vals.tolist(),stim_over_off=(vals[1]/vals[0]).tolist(),hold_over_stim=(vals[2]/vals[1]).tolist(),hold_over_off=(vals[2]/vals[0]).tolist())
 return dict(kind=kind,n=len(records),measures=['1–60 Hz power','13–60 Hz power'],summary={k:boot([r[k] for r in records.values()]) for k in ('stim_over_off','hold_over_stim','hold_over_off')},per_network=records)


# Package 1 shares this owner with the prior recording audit; old modes retain their pinned estimators.
L1_BANDS=((1,8),(8,13),(13,30),(30,60),(1,60))
L1_FEATURES=['power_1_8','power_8_13','power_13_30','power_30_60','power_1_60',
 'inhibitory_share_30_60','fast_slow','exponent_30_50','exponent_40_60','md_power_1_60',
 'amplitude_correlation_1_8','amplitude_correlation_8_13','amplitude_correlation_13_30','amplitude_correlation_30_60']
L1_TARGETS=['effective_recurrence','pv_inhibition','som_inhibition','total_inhibition','synaptic_EI','gain','md2_rate',
 'md1_rate','pyramidal_rate','pv_rate','som_rate','vip_rate','cortical_drive_md1','cortical_drive_md2']
L1_LINKS=[('power_1_8','effective_recurrence'),('power_30_60','pv_inhibition'),
 ('inhibitory_share_30_60','pv_inhibition'),('fast_slow','synaptic_EI'),
 ('exponent_30_50','synaptic_EI'),('exponent_40_60','synaptic_EI'),('md_power_1_60','md2_rate'),
 ('md_power_1_60','gain')]+[(x,y) for x in L1_FEATURES[10:] for y in ('md2_rate','gain')]

def l1_boot(v):
 a=np.asarray(v,float);assert np.isfinite(a).all()
 ix=np.random.default_rng(20261126).integers(len(a),size=(10000,len(a)))
 return np.concatenate([np.median(a,axis=0)[None],np.percentile(np.median(a[ix],axis=1),[2.5,97.5],axis=0)]).tolist()

def l1_integrate(a,n):
 f=np.fft.rfftfreq(n,1/fs)
 return np.stack([a[...,((f>=lo)&(f<hi))].sum(-1) for lo,hi in L1_BANDS],-1)

def l1_components(E,I,field=None):
 sys.path.insert(0,str(Path.home()/'fig4_loopread_20261119'))
 from interaction_measures_pinned_20261119 import mazzoni_causal_field as forward
 ae=forward(E.T,np.zeros_like(I.T)).T;ai=forward(np.zeros_like(E.T),I.T).T
 P=ae+ai;start=23;n=P.shape[1]-start
 error=None if field is None else float(np.max(abs(P[:,start:]-field[:,start:]))/max(np.max(abs(field[:,start:])),1e-12))
 if error is not None and error>=1e-5:raise ValueError(('field reconstruction',error))
 a=spectrum(ae[:,start:]);b=spectrum(ai[:,start:]);parts=np.stack([l1_integrate(abs(a)**2,n),l1_integrate(abs(b)**2,n),l1_integrate(2*(a*b.conj()).real,n)],-1)
 total=l1_integrate(abs(a+b)**2,n);cerr=float(np.max(abs(parts.sum(-1)-total))/max(np.max(total),1e-12))
 if cerr>=1e-5:raise ValueError(('power reconstruction',cerr))
 return P[:,start:],total,parts,error,cerr

def l1_extract(manifest,input_root=None):
 from scipy.signal import butter,sosfiltfilt,hilbert
 from scipy.stats import theilslopes
 rows=json.loads(Path(manifest).read_text());out=[];hashes={};cache={}
 for row in rows:
  arms={}
  for arm,raw in row.items():
   if arm not in ('H','F','U','B','HC'):continue
   p=Path(raw) if input_root is None else Path(input_root)/str(raw).lstrip('/')
   if not p.exists():raise FileNotFoundError(p)
   if str(p) in cache:arms[arm]=cache[str(p)];continue
   with np.load(p) as z:
    E=np.asarray(z['exc'],float);I=np.asarray(z['inh'],float)
    if E.shape!=(256,300) or I.shape!=E.shape:raise ValueError((p,E.shape,I.shape))
    field=np.asarray(z['field_pfc_mazzoni'],float) if 'field_pfc_mazzoni' in z else None
    P,total,parts,error,cerr=l1_components(E,I,field)
    M=(np.asarray(z['md1c'],float)+np.asarray(z['md2c'],float))[:,23:]/2
    if 'field_md_current' in z and not np.allclose(M,z['field_md_current'][:,23:],rtol=1e-5,atol=1e-6):raise ValueError('pooled MD mismatch')
    spec=abs(spectrum(P))**2;freq=np.fft.rfftfreq(P.shape[1],1/fs)
    exponents=[]
    for lo,hi in ((30,50),(40,60)):
     ix=(freq>=lo)&(freq<hi)
     exponents.append([-float(theilslopes(np.log10(np.maximum(v[ix],1e-30)),np.log10(freq[ix]))[0]) for v in spec])
    coh=[]
    for lo,hi in L1_BANDS[:4]:
     sos=butter(3,[lo,hi],btype='bandpass',fs=fs,output='sos')
     A=abs(hilbert(sosfiltfilt(sos,P,axis=1),axis=1));D=abs(hilbert(sosfiltfilt(sos,M,axis=1),axis=1))
     A-=A.mean(1,keepdims=True);D-=D.mean(1,keepdims=True)
     coh.append((A*D).sum(1)/np.maximum(np.sqrt((A*A).sum(1)*(D*D).sum(1)),1e-30))
    F=np.column_stack([total,parts[:,3,1]/np.maximum(total[:,3],1e-30),total[:,3]/np.maximum(total[:,0],1e-30),*exponents,l1_integrate(abs(spectrum(M))**2,M.shape[1])[:,4],*coh])
    C=np.asarray(z['curr'],float);R=np.asarray(z['resid'],float);W=np.asarray(z['winrate'],float)[:,1]
    rec=(C[...,0,0]+R[...,0]).mean(1);pv=-C[...,0,1].mean(1);som=-C[...,0,2].mean(1);inh=-C[...,0,1:4].sum(-1).mean(1)
    targets=np.column_stack([rec,pv,som,inh,rec/np.maximum(inh,1e-12),np.asarray(z['g']).mean(1),W[:,5],W[:,4],W[:,0],W[:,1],W[:,2],W[:,3],C[...,4,0].mean(1),C[...,5,0].mean(1)])
    meta=json.loads(str(z['meta']));ref={'features':F.tolist(),'targets':targets.tolist(),'parts':parts.mean(0).tolist(),'power':total.mean(0).tolist(),'field_error':error,'power_error':cerr,'meta':meta,'path':raw,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'lab':z['lab'].tolist()}
    if not np.isfinite(F).all() or not np.isfinite(targets).all():raise ValueError(('nonfinite',p))
   arms[arm]=ref;cache[str(p)]=ref
  for arm in arms:
   if arms[arm]['lab']!=arms['F']['lab']:raise ValueError(('unpaired task',row['net'],arm))
  out.append(dict(net=row['net'],fault=row['fault'],arms=arms))
  print('extracted',row['fault'],row['net'],flush=True)
 return dict(rows=out,features=L1_FEATURES,targets=L1_TARGETS,bands=L1_BANDS,links=L1_LINKS,window_s=.554,resolution_hz=fs/277,low_frequency_limit='short reset-trial delay; not a continuous 1 Hz assay')

def l1_rho(x,y,draws,control=None):
 from scipy.stats import rankdata,spearmanr
 x=np.asarray(x);y=np.asarray(y);keep=np.isfinite(x)&np.isfinite(y);x=x[keep];y=y[keep];n=len(x)
 z=None if control is None else np.asarray(control)[keep]
 if n<4 or np.ptp(x)==0 or np.ptp(y)==0:return dict(rho=None,interval=None,p=None,n=n)
 rho,p=spearmanr(x,y);idx=np.random.default_rng(20261126).integers(n,size=(draws,n))
 a=rankdata(x[idx],axis=1);b=rankdata(y[idx],axis=1);a-=a.mean(1,keepdims=True);b-=b.mean(1,keepdims=True)
 den=np.sqrt((a*a).sum(1)*(b*b).sum(1));valid=den>0;rv=(a[valid]*b[valid]).sum(1)/den[valid]
 if z is not None and np.ptp(z)>0:
  from scipy.stats import t as student
  def partial(xx,yy,zz):
   xx=rankdata(xx,axis=-1);yy=rankdata(yy,axis=-1);zz=rankdata(zz,axis=-1)
   xx-=xx.mean(-1,keepdims=True);yy-=yy.mean(-1,keepdims=True);zz-=zz.mean(-1,keepdims=True)
   zzden=np.maximum((zz*zz).sum(-1,keepdims=True),1e-30)
   xx-=((xx*zz).sum(-1,keepdims=True)/zzden)*zz;yy-=((yy*zz).sum(-1,keepdims=True)/zzden)*zz
   dd=np.sqrt((xx*xx).sum(-1)*(yy*yy).sum(-1));return (xx*yy).sum(-1)/np.maximum(dd,1e-30),dd
  rho,_=partial(x,y,z);rv,dd=partial(x[idx],y[idx],z[idx]);valid=dd>0;rv=rv[valid]
  p=2*student.sf(abs(float(rho))*np.sqrt((n-3)/max(1-float(rho)**2,1e-15)),n-3)
 return dict(rho=float(rho),interval=np.percentile(rv,[2.5,97.5]).tolist(),p=float(p),n=n,valid_resamples=int(valid.sum()))

def l1_analyze(files):
 data=[r for p in files for r in json.loads(Path(p).read_text())['rows']];groups={};per={}
 for row in data:
  key=row['fault']+':'+row['net'];per[key]={};groups.setdefault(row['fault'],[]).append(row)
  for arm,item in row['arms'].items():
   f=np.asarray(item['features']);t=np.asarray(item['targets']);rule=np.asarray(item['lab'])//2
   per[key][arm]={name+'~'+target:{'raw':l1_rho(f[:,L1_FEATURES.index(name)],t[:,L1_TARGETS.index(target)],1000),'rule_partial':l1_rho(f[:,L1_FEATURES.index(name)],t[:,L1_TARGETS.index(target)],1000,rule)} for name,target in L1_LINKS}
 summary={};links={}
 for fault,rows in groups.items():
  rows=sorted(rows,key=lambda r:r['net']);summary[fault]={};links[fault]={}
  for arm in ('H','F','U','B','HC'):
   ok=[r for r in rows if arm in r['arms']]
   if not ok:continue
   vals=np.array([np.asarray(r['arms'][arm]['targets']).mean(0) for r in ok]);idx=np.random.default_rng(20261126).integers(len(ok),size=(10000,len(ok)))
   summary[fault][arm]={'n':len(ok),'targets':dict(zip(L1_TARGETS,np.stack([np.median(vals,0),*np.percentile(np.median(vals[idx],1),[2.5,97.5],axis=0)]).T.tolist()))}
   if arm=='H':continue
   fx=[];tx=[];powers=[];shares=[]
   for row in ok:
    if 'H' not in row['arms']:continue
    a=row['arms'][arm];h=row['arms']['H'];f=np.asarray(a['features']).mean(0);fh=np.asarray(h['features']).mean(0);t=np.asarray(a['targets']).mean(0);th=np.asarray(h['targets']).mean(0)
    fx.append(f-fh);tx.append(t-th);powers.append(np.asarray(a['power'])/np.maximum(h['power'],1e-30));shares.append(np.asarray(a['parts'])/np.maximum(np.asarray(a['power'])[:,None],1e-30))
   fx=np.array(fx);tx=np.array(tx);powers=np.array(powers);shares=np.array(shares)
   summary[fault][arm]['power_over_intact']=l1_boot(powers);summary[fault][arm]['component_shares']=l1_boot(shares)
   severity=np.array([r['arms']['F']['meta']['sev'] for r in ok if 'H' in r['arms']])
   result={name+'~'+target:l1_rho(fx[:,L1_FEATURES.index(name)],tx[:,L1_TARGETS.index(target)],10000) for name,target in L1_LINKS}
   for name,target in L1_LINKS:result[name+'~'+target]['severity_partial']=l1_rho(fx[:,L1_FEATURES.index(name)],tx[:,L1_TARGETS.index(target)],10000,severity)
   valid=sorted([(v['p'],k) for k,v in result.items() if v['p'] is not None]);m=len(L1_LINKS);last=0
   for j,(p,k) in enumerate(valid):last=max(last,min(1,p*(m-j)));result[k]['holm_p']=last
   links[fault][arm]=result
 return dict(cohort=summary,across_network_fault_minus_intact_links=links,within_network_trial_links=per,rows=data,bands=L1_BANDS,feature_names=L1_FEATURES,target_names=L1_TARGETS,provenance='signed spectral components; associations do not prove causal biomarkers',noise_and_gain='Package 3 qualification pending')

def l1_continuous():
 sys.path.insert(0,str(Path.home()/'fig4_readsearch_20261121'));import read_harness_20261121 as rh
 im=rh.load_im();records={}
 for net,path,_ in rh.sessions():
  with np.load(path) as z:
   P=z['withhold|field_pfc_mazzoni'];E=z['withhold|exc'];I=z['withhold|inh'];n=len(P)//T
   ae=im.mazzoni_causal_field(E,np.zeros_like(I));ai=im.mazzoni_causal_field(np.zeros_like(E),I)
   err=float(np.max(abs(ae+ai-P))/max(np.max(abs(P)),1e-12));assert err<1e-5
   A=spectrum(windows(ae));B=spectrum(windows(ai));parts=np.stack([l1_integrate(abs(A)**2,T),l1_integrate(abs(B)**2,T),l1_integrate(2*(A*B.conj()).real,T)],-1)
   total=l1_integrate(abs(A+B)**2,T);cerr=float(np.max(abs(parts.sum(-1)-total))/max(np.max(total),1e-12));assert cerr<1e-5
   end=(np.arange(n)+1)*T-1;start=end-T+1;gap=z['gap_g'];st=z['sched_state'];first=int(np.min(z['sched_blocks'][:,1]));a=np.searchsorted(gap,start,side='right')-1;b=np.searchsorted(gap,end,side='right')-1;pure=(a>=first)&(st[a]==st[b])
   states={str(k):{'power':total[pure&(st[b]==k)].mean((0,1)).tolist(),'components':parts[pure&(st[b]==k)].mean((0,1)).tolist(),'windows':int((pure&(st[b]==k)).sum()),'lanes':int(P.shape[1])} for k in range(4) if np.any(pure&(st[b]==k))}
   records[net]=dict(states=states,path=path,sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),field_error=err,power_error=cerr)
  print('continuous',net,flush=True)
 summary={}
 for k in ('1','2','3'):
  ok=[r for r in records.values() if '0' in r['states'] and k in r['states']];rat=[];parts=[]
  for r in ok:
   h=np.asarray(r['states']['0']['power']);a=r['states'][k];rat.append(np.asarray(a['power'])/h);parts.append(np.asarray(a['components'])/h[:,None])
  summary[k]=dict(n=len(ok),power_over_intact=l1_boot(rat),components_over_intact_total=l1_boot(parts))
 return dict(n=len(records),bands=L1_BANDS,summary=summary,per_network=records,missing='No contemporaneous PV/SOM source currents, applied gain or population firing time series are saved in these continuous archives; source-resolved correlations require capture.')



def l1_trial_locked():
 sys.path.insert(0,str(Path.home()/'fig4_readsearch_20261121'));import read_harness_20261121 as rh
 records={}
 for net,path,_ in rh.sessions():
  with np.load(path) as z:
   gap=z['gap_g'].astype(int);trial=z['trial_g_hidden'].astype(int);state=z['sched_state'].astype(int)
   P=z['withhold|field_pfc_mazzoni'].astype(float);N,B=P.shape;layout=z['layout'].astype(int)
   assert np.all(trial-gap==z['gap_frames']*10) and np.all(layout[:,0]==2)
   assert np.array_equal(layout[:,2],gap) and np.array_equal(layout[:,3],trial-gap+820)
   assert np.array_equal(gap[1:],trial[:-1]+820) and trial[-1]+820==N
   sid=np.searchsorted(gap,np.arange(N),side='right')-1
   nw=N//T;start=np.arange(nw)*T;end=start+T-1
   pure=(sid[start]>=2)&(state[sid[start]]==state[sid[end]])
   record=dict(path=path,sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),trials=len(trial),lanes=B,
    task_duration_s=820/fs,intertrial_interval_s=sorted(set(np.diff(trial)/fs)),gap_s=sorted(set((trial-gap)/fs)),
    source_keys=[k for k in z.files if k.startswith('withhold|')],contacts={})
   for contact,field in [('PFC',P),('MD',z['withhold|field_md_current'].astype(float))]:
    X=spectrum(windows(field));total=l1_integrate(abs(X)**2,T);record['contacts'][contact]={}
    for kind in ('in_sample','cross_fit'):
     template=np.zeros_like(field)
     for k in range(4):
      ids=np.flatnonzero((state==k)&(np.arange(len(trial))>=2));assert len(ids)>=4
      for parity in (0,1):
       test=ids[ids%2==parity];fit=ids if kind=='in_sample' else ids[ids%2!=parity]
       wave=np.mean([field[t:t+820] for t in trial[fit]],axis=0)
       blank=np.concatenate([field[a:b] for a,b in zip(gap[fit],trial[fit])]).mean(0)
       for j in test:template[gap[j]:trial[j]]=blank;template[trial[j]:trial[j]+820]=wave
     A=spectrum(windows(template));R=spectrum(windows(field-template))
     parts=np.stack([l1_integrate(abs(A)**2,T),l1_integrate(abs(R)**2,T),l1_integrate(2*(A*R.conj()).real,T)],-1)
     err=float(np.max(abs(parts.sum(-1)-total))/max(np.max(total),1e-30));assert err<1e-10
     states={str(k):dict(total=total[pure&(state[sid[end]]==k)].mean((0,1)).tolist(),parts=parts[pure&(state[sid[end]]==k)].mean((0,1)).tolist(),windows=int((pure&(state[sid[end]]==k)).sum())) for k in range(4)}
     assert all(v['windows']>0 for v in states.values())
     record['contacts'][contact][kind]=dict(states=states,reconstruction_error=err)
   records[net]=record
  print('trial split',net,flush=True)
 summary={}
 for contact in ('PFC','MD'):
  summary[contact]={}
  for kind in ('in_sample','cross_fit'):
   summary[contact][kind]={}
   for k in range(4):
    rows=[r['contacts'][contact][kind]['states'] for r in records.values()]
    total=np.array([r[str(k)]['total'] for r in rows]);parts=np.array([r[str(k)]['parts'] for r in rows]);h=np.array([r['0']['total'] for r in rows]);hr=np.array([r['0']['parts'] for r in rows])
    summary[contact][kind][str(k)]=dict(n=len(rows),parts_over_same_total=l1_boot(parts/total[...,None]),total_over_intact=l1_boot(total/h),residual_over_intact_residual=l1_boot(parts[...,1]/hr[...,1]))
 return dict(summary=summary,per_network=records,bands=L1_BANDS,terms=['task_template_auto_power','residual_auto_power','signed_cross_power'],window_s=3.2,device_clock='offline mechanism audit only; no task timing is supplied to a device',rest='No matched rest arms in these sessions; residual is not proof of autonomous oscillation.')
def l1_som_comparison():
 data=json.loads((base/'signature_mechanism-analyze.json').read_text());out={};per={}
 metrics=('som_inhibition','som_rate','pv_inhibition','effective_recurrence','gain','cortical_drive_md2')
 for fault in ('gain','pv','recurrent'):
  rows=[r for r in data['rows'] if r['fault']==fault];per[fault]={}
  for r in rows:
   h=np.asarray(r['arms']['H']['targets']).mean(0);f=np.asarray(r['arms']['F']['targets']).mean(0)
   per[fault][r['net']]={k:dict(healthy=float(h[L1_TARGETS.index(k)]),fault=float(f[L1_TARGETS.index(k)]),ratio=float(f[L1_TARGETS.index(k)]/h[L1_TARGETS.index(k)])) for k in metrics}
  out[fault]={k:dict(ratio=l1_boot([v[k]['ratio'] for v in per[fault].values()]),below_intact=sum(v[k]['ratio']<1 for v in per[fault].values()),n=len(rows)) for k in metrics}
 common=sorted(set(per['gain'])&set(per['recurrent']))
 matched={k:dict(n=len(common),gain_minus_recurrent_ratio=l1_boot([per['gain'][n][k]['ratio']-per['recurrent'][n][k]['ratio'] for n in common]),gain_below_recurrent=sum(per['gain'][n][k]['ratio']<per['recurrent'][n][k]['ratio'] for n in common)) for k in metrics}
 return dict(summary=out,matched=matched,per_network=per,window='600 ms reset-trial delay; not cue or continuous',source='signature_mechanism-analyze.json',source_sha256=hashlib.sha256((base/'signature_mechanism-analyze.json').read_bytes()).hexdigest(),scope='model internal state; no demonstrated field-only read')
def d6_prepare():
 import shlex
 sys.path.insert(0,str(Path.home()/'grid_20261112/schmitt_fig3_20261115'));import schmitt_fig3 as sch
 assert (sch.SRC,sch.NSUB,sch.NCELL,sch.NSEG,sch.NT)==('g3',40,13,128,256), 'D6 fixed Schmitt subset configuration'
 parent=Path.home()/'b12_b15_20261123/b13_source';old=Path('/var/tmp/alexdoran_recfree_20261125');rows={}
 for net in sch.ORIG:
  command=shlex.split((old/f'out_cf_{net}/command.txt').read_text());ck=Path(command[command.index('--ckpt')+1])
  table=old/f'tables/pyr_synaptic_gain_loss_{net}_p100.npz';u=np.load(table)['u'];assert u.shape==(820,256) and np.unique(u).size==1 and u.min()>0
  pool=sch.cell_pool(sch.task_dump(net,['spike_e'])['spike_e'],sch.rest_dump(net));rng=np.random.default_rng(sch._seed(net));subsets=[]
  for _ in range(sch.NSUB):
   subsets.append(np.sort(rng.choice(pool,sch.NCELL,replace=False)).tolist());rng.choice(sch.NT,sch.NSEG,replace=False)
  ids=sorted({x for subset in subsets for x in subset});tables={}
  for q in (.0625,.125,.25):
   out=base/f'D6_{net}_q{q:g}.npz';np.savez_compressed(out,u=(u*q).astype(np.float32));tables[str(q)]=dict(path=str(out),amplitude=float((u*q)[0,0]),sha256=hashlib.sha256(out.read_bytes()).hexdigest())
  rows[net]=dict(checkpoint=str(ck),checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),base_table=str(table),base_table_sha256=hashlib.sha256(table.read_bytes()).hexdigest(),base_amplitude=float(u[0,0]),tables=tables,pool=pool.tolist(),subsets=subsets,capture_ids=ids)
  print('D6 prepared',net,'capture cells',len(ids),flush=True)
 return dict(status='PREPARED_NOT_LAUNCHED',networks=rows,pilots=['s1013','s1014'],coherences=[.65,.55],catch=1.,primary_dose=.125,calibration_seed=97680000,test_seed=97681000,catch_seed=97682000,original_identity_seed=97661000,parent=str(parent/'dbs_eval_mechwire.py'),parent_sha256=hashlib.sha256((parent/'dbs_eval_mechwire.py').read_bytes()).hexdigest(),core_parent_sha256=hashlib.sha256((parent/'mechwire_core.py').read_bytes()).hexdigest(),core_scoped_sha256=hashlib.sha256((base/'d6_mechwire_core.py').read_bytes()).hexdigest(),source_scope='continuous filtered current in reset trials; transfer from delay-timed SSFO')

def d6_evaluate(net,coherence,stage,capture):
 import os,runpy,importlib.util
 plan=json.loads((base/'signature_d6-prepare.json').read_text());row=plan['networks'][net];parent=Path(plan['parent']);core=base/'d6_mechwire_core.py'
 assert capture in ('parent','off','on') and stage in ('identity','zero','calibration','test','catch')
 for path,sha in [(parent,plan['parent_sha256']),(parent.with_name('mechwire_core.py'),plan['core_parent_sha256']),(core,plan['core_scoped_sha256']),(Path(row['checkpoint']),row['checkpoint_sha256'])]+[(Path(v['path']),v['sha256']) for v in row['tables'].values()]:
  if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:raise ValueError(('D6 input identity',str(path)))
 c=float(coherence);assert c in (plan['coherences'] if stage!='catch' else [1.])
 nb=1 if stage in ('identity','zero','calibration') else 4;seed=plan['original_identity_seed'] if stage in ('identity','zero') else plan[stage+'_seed']
 doses=[] if stage in ('identity','zero') else ([.125] if stage=='catch' else [.0625,.125,.25])
 key=f'd6_{stage}_{net}_c{round(c*100):03d}_{capture}';out=base/key
 if out.exists():raise FileExistsError(out)
 out.mkdir();spec=[f'intact_off:NONE::0:{net}']+[f'q{q:g}:{row["tables"][str(q)]["path"]}::0:{net}' for q in doses]
 if stage=='zero':
  zero=base/'D6_ZERO.npz'
  if not zero.exists():np.savez_compressed(zero,u=np.zeros((820,256),np.float32))
  z=np.load(zero)['u'];assert z.shape==(820,256) and np.count_nonzero(z)==0
  spec.append(f'zero:{zero}::0:{net}')
 for k in list(os.environ):
  if k.startswith('MW_'):del os.environ[k]
 os.environ.update(MW_OUTD=str(out),MW_GROUPS='pvx',MW_NB=str(nb),MW_NOWRITE='1',MW_W0='0' if stage in ('identity','zero') else '420',MW_W1='820' if stage in ('identity','zero') else '720',MW_SEED0=str(seed),MW_MD_EPOCH_COUNTS='1',MW_EXTRA_U=';'.join(spec))
 if capture=='on':os.environ['MW_D6_IDS']=','.join(map(str,row['capture_ids']))
 args=[str(parent),'--mode','mechwire','--ckpt',row['checkpoint'],'--name',key,'--ceilchk_run',f'F2R4_pv_output_hypo_{net}','--fault','pv_output_hypo','--sev','0.8','--B','64','--checks','0','--sanity','0','--npz_lite','1','--save_current_fields','1','--pcoh_conflict',str(c)]
 here=Path.home()/'remote-work/ZFINAL_20261001/scratchpad/opt/dbs';side=out/'sidecars';side.mkdir();prov=side/'prov';prov.mkdir()
 for link,target in [(here/f'dbs_{key}.json',side/f'dbs_{key}.json'),(here/f'dbs_{key}.npz',side/f'dbs_{key}.npz'),(here/'prov'/f'DBS_{key}',prov)]:
  if link.exists() or link.is_symlink():raise FileExistsError(link)
  link.symlink_to(target,target_is_directory=target==prov)
 config=dict(runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),argv=args,environment={k:v for k,v in os.environ.items() if k.startswith(('MW_','EVAL_'))},plan_sha256=hashlib.sha256((base/'signature_d6-prepare.json').read_bytes()).hexdigest(),parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),core_sha256=plan['core_parent_sha256'] if capture=='parent' else hashlib.sha256(core.read_bytes()).hexdigest(),checkpoint_sha256=row['checkpoint_sha256'])
 assert config['parent_sha256']==plan['parent_sha256'] and hashlib.sha256(Path(row['checkpoint']).read_bytes()).hexdigest()==row['checkpoint_sha256']
 (out/'command.json').write_text(json.dumps(config,indent=1))
 if capture!='parent':
  specmod=importlib.util.spec_from_file_location('mechwire_core',core);module=importlib.util.module_from_spec(specmod);sys.modules['mechwire_core']=module;specmod.loader.exec_module(module)
 os.chdir(parent.parent);sys.argv=args
 try:runpy.run_path(str(parent),run_name='__main__')
 except SystemExit as e:
  if e.code not in (0,None):raise
 return dict(stage=stage,net=net,coherence=c,capture=capture,path=str(out))
def d6_identity_audit(net):
 ref=json.loads((base/'D6_C45_FIRST64_REFERENCE.json').read_text())[net];record={};arrays={}
 for stage,cap in (('identity','parent'),('identity','off'),('identity','on'),('zero','on')):
  p=base/f'd6_{stage}_{net}_c065_{cap}'/f'MW_{net}_intact_off.npz'
  with np.load(p) as z:arrays[stage+':'+cap]={k:z[k] for k in z.files if k!='meta'}
  record[stage+':'+cap]=dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
 original=arrays['identity:parent'];strict={}
 for name,row in arrays.items():
  if not set(original).issubset(row):raise ValueError(('D6 missing original arrays',name,sorted(set(original)-set(row))))
  keys=sorted(original);bad=[k for k in keys if not np.array_equal(original[k],row[k])]
  strict[name]=dict(shared=len(keys),mismatches=bad)
  if bad:raise ValueError(('D6 same-hardware identity',net,name,bad))
 with np.load(base/f'd6_zero_{net}_c065_on'/f'MW_{net}_zero.npz') as z:
  row=arrays['zero:on'];assert set(row).issubset(z.files), 'D6 zero arm dropped arrays'
  keys=sorted(row);bad=[k for k in keys if not np.array_equal(z[k],row[k])]
  if bad:raise ValueError(('D6 zero table',net,bad))
 archive={k:hashlib.sha256(np.ascontiguousarray(original[k]).tobytes()).hexdigest()==v['sha256'] for k,v in ref['first64'].items() if k in original}
 for k in ('cue','ctxhl','instructed_modality','lab','tc'):
  if not archive.get(k):raise ValueError(('D6 archived task identity',net,k))
 return dict(net=net,status='SAME_HARDWARE_IDENTITY_PASS_ARCHIVE_TASK_PASS',same_hardware=strict,archive_first64_array_matches=archive,archive_scope='workpc reference versus dl replay; numerical discrepancies reported, not hidden',archive=ref,arms=record)
def d6_pilot_gate(net):
 identity=json.loads((base/f'signature_d6-audit_{net}.json').read_text());assert identity['status']=='SAME_HARDWARE_IDENTITY_PASS_ARCHIVE_TASK_PASS'
 plan=json.loads((base/'signature_d6-prepare.json').read_text());ids=plan['networks'][net]['capture_ids']
 data={};checks={};rates={};acc={}
 for c in (.65,.55):
  folder=base/f'd6_calibration_{net}_c{round(c*100):03d}_on';data[c]={};rates[c]=[]
  for arm in ('intact_off','q0.0625','q0.125','q0.25'):
   with np.load(folder/f'MW_{net}_{arm}.npz') as z:d={k:z[k] for k in z.files if k!='meta'};meta=json.loads(str(z['meta']))
   assert meta['d6_ids']==ids and d['d6_spikes_pre'].shape==(64,820,len(ids)), 'D6 missing/frozen capture mismatch'
   assert len(d['pred'])==64 and all(np.isfinite(v).all() for v in d.values() if np.issubdtype(v.dtype,np.number))
   data[c][arm]=d;rates[c].append(float(d['md_emitted'][:,0].sum()/(64*1.64*256)))
   if arm!='intact_off':
    assert all(np.array_equal(d[k],data[c]['intact_off'][k]) for k in ('lab','tc','cue','ctxhl','instructed_modality','d6_task_x_sha256','d6_task_y_sha256'))
  f=data[c]['intact_off'];acc[c]=[float((f['pred'][f['instructed_modality']==k]==f['lab'][f['instructed_modality']==k]).mean()) for k in (0,1)]
 for k in ('lab','tc','instructed_modality','ctxhl','d6_task_y_sha256'):assert np.array_equal(data[.65]['intact_off'][k],data[.55]['intact_off'][k]),('D6 difficulty pairing',k)
 checks['intact_standard_above65']=np.mean(acc[.65])>=.65
 checks['hard_task_informative']=.65<=np.mean(acc[.55])<.95
 checks['harder_at_least5_points']=np.mean(acc[.65])-np.mean(acc[.55])>=.05
 with np.load(base/f'd6_catch_{net}_c100_on'/f'MW_{net}_intact_off.npz') as z:
  hit=z['pred']==z['lab'];inst=z['instructed_modality'];catch=[float(hit[inst==k].mean()) for k in (0,1)];overall=float(hit.mean())
 checks['strong_cue_intact_health']=overall>=.9 and min(catch)>=.8
 r=np.asarray(rates[.65]);rise=r/r[0]-1
 checks['neural_direction']=np.all(np.diff(r)>=-.01*r[0]) and rise[1]>0 and .02<=rise[2]<=.25
 checks={k:bool(v) for k,v in checks.items()}
 return dict(net=net,status='PILOT_GATE_PASS' if all(checks.values()) else 'PILOT_GATE_FAIL',checks=checks,calibration_rule_accuracy=acc,catch_accuracy=catch,catch_overall=overall,pooled_md_hz=rates,primary_md_relative_rise=float(rise[2]),scope='calibration and OFF catch only; held-out treatment outcomes remain unopened')
def d6_extract(scope):
 import ast,zipfile
 plan=json.loads((base/'signature_d6-prepare.json').read_text());nets=plan['pilots'] if scope=='pilot' else list(plan['networks']);rows={}
 owner=Path.home()/'b16_score_20261124/canon_verdict.py';src=owner.read_text();node=next(n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name=='b16_sdt');ctx={'np':np};exec(compile(ast.Module(body=[node],type_ignores=[]),str(owner),'exec'),ctx);sdt=ctx['b16_sdt']
 for net in nets:
  rows[net]={}
  for c in (.65,.55,1.):
   stage='catch' if c==1. else 'test';arms=('intact_off','q0.125') if c==1. else ('intact_off','q0.0625','q0.125','q0.25');rows[net][str(c)]={};reference=None
   for arm in arms:
    p=base/f'd6_{stage}_{net}_c{round(c*100):03d}_on'/f'MW_{net}_{arm}.npz'
    assert (p.parent/'EVALUATION_DONE.json').exists(), ('D6 incomplete cell',str(p.parent))
    command=json.loads((p.parent/'command.json').read_text())
    assert command['plan_sha256']==hashlib.sha256((base/'signature_d6-prepare.json').read_bytes()).hexdigest()
    assert command['parent_sha256']==plan['parent_sha256'] and command['core_sha256']==plan['core_scoped_sha256'] and command['checkpoint_sha256']==plan['networks'][net]['checkpoint_sha256']
    with np.load(p) as z:
     meta=json.loads(str(z['meta']));assert meta['seed0']==plan[stage+'_seed'] and meta['d6_pcoh']==c and meta['d6_ids']==plan['networks'][net]['capture_ids']
     with zipfile.ZipFile(p) as archive:
      with archive.open('d6_spikes_pre.npy') as stream:version=np.lib.format.read_magic(stream);shape,_,_=np.lib.format._read_array_header(stream,version)
     assert shape==(256,820,len(meta['d6_ids']))
     d={k:z[k] for k in ('pred','lab','tc','instructed_modality','cue','ctxhl','d6_task_x_sha256','d6_task_y_sha256','d6_wrong_ctx_choice','d6_wrong_polarity_choice','d6_wrong_combined_choice')};assert len(d['pred'])==256
     expected=None if arm=='intact_off' else plan['networks'][net]['tables'][arm[1:]]
     assert meta['path']==(None if expected is None else expected['path'])
     if expected is not None:assert hashlib.sha256(Path(expected['path']).read_bytes()).hexdigest()==expected['sha256']
     if reference is None:reference=d
     else:assert all(np.array_equal(d[k],reference[k]) for k in d if k!='pred')
     hit=d['pred']==d['lab'];rule=d['instructed_modality'];assert set(np.unique(rule))=={0,1} and np.array_equal(d['tc'],d['lab']+1) and np.array_equal(rule,d['lab']//2)
     accuracy=[float(hit[rule==k].mean()) for k in (0,1)];response=d['pred']+1
     labels=np.stack([hit,response==d['d6_wrong_ctx_choice'],response==d['d6_wrong_polarity_choice'],response==d['d6_wrong_combined_choice']],1);assert np.all(labels.sum(1)==1)
     values=dict(dprime=float(sdt(d['pred'],d['lab'])[0]),criterion=float(sdt(d['pred'],d['lab'])[1]),balanced_accuracy=float(np.mean(accuracy)),pooled_accuracy=float(hit.mean()),look_accuracy=accuracy[0],listen_accuracy=accuracy[1])
     for k,j in (('executive_error',1),('sensory_error',2),('combined_error',3)):values[k]=float(np.mean([labels[rule==r,j].mean() for r in (0,1)]))
     values['md_hz']=float(z['md_emitted'][:,0].sum()/(256*1.64*256));values['gain']=float(z['g'].mean());C=z['curr'];R=z['resid'];values['recurrence']=float((C[...,0,0]+R[...,0]).mean());values['pv_inhibition']=float(-C[...,0,1].mean());values['som_inhibition']=float(-C[...,0,2].mean())
     rows[net][str(c)][arm]=dict(metrics=values,trials={k:v.tolist() for k,v in d.items()},path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    print('D6 read',net,c,arm,flush=True)
  for k in ('lab','tc','instructed_modality','ctxhl','d6_task_y_sha256'):assert rows[net]['0.65']['intact_off']['trials'][k]==rows[net]['0.55']['intact_off']['trials'][k], ('D6 held-out difficulty pairing',net,k)
 return dict(scope=scope,rows=rows,sdt_owner=str(owner),sdt_owner_sha256=hashlib.sha256(owner.read_bytes()).hexdigest(),sdt_function_source=ast.get_source_segment(src,node),plan=plan,scope_limit='existing exposed networks; independent new trials, not new-network transfer')

def d6_summarize(path):
 d=json.loads(Path(path).read_text());rows=d['rows'];per={}
 assert set(rows)==set(d['plan']['pilots'] if d['scope']=='pilot' else d['plan']['networks']), 'D6 exact frozen cohort required'
 def estimate(v):
  good=[x for x in v if x is not None]
  return dict(estimate=l1_boot(good) if good else None,positive=sum(x>0 for x in good),n=len(good),n_total=len(v),n_undefined=len(v)-len(good))
 metrics=('dprime','balanced_accuracy','look_accuracy','listen_accuracy','executive_error','sensory_error','combined_error','md_hz','gain','recurrence','pv_inhibition','som_inhibition')
 for net,states in rows.items():
  per[net]={}
  for c,arms in states.items():
   off=arms['intact_off']['metrics'];per[net][c]={}
   for arm,a in arms.items():
    if arm=='intact_off':continue
    q=a['metrics'];delta={k:q[k]-off[k] for k in metrics};delta['relative_error_reduction']=(q['balanced_accuracy']-off['balanced_accuracy'])/(1-off['balanced_accuracy']) if off['balanced_accuracy']<1 else None;per[net][c][arm]=delta
  per[net]['primary_interaction']={k:per[net]['0.55']['q0.125'][k]-per[net]['0.65']['q0.125'][k] for k in metrics}
 summary={}
 for c in ('0.65','0.55','1.0'):
  summary[c]={}
  for arm in per[next(iter(per))][c]:
   summary[c][arm]={k:estimate([r[c][arm][k] for r in per.values()]) for k in (*metrics,'relative_error_reduction')}
 interaction={k:estimate([r['primary_interaction'][k] for r in per.values()]) for k in metrics}
 supported=d['scope']=='all' and summary['0.55']['q0.125']['dprime']['estimate'][1]>0 and interaction['dprime']['estimate'][1]>0
 return dict(scope=d['scope'],n=len(rows),summary=summary,interaction=interaction,primary_supported=bool(supported),verdict='PILOT_ONLY_NO_COHORT_VERDICT' if d['scope']=='pilot' else ('SUPPORTED' if supported else 'NOT_SUPPORTED'),per_network=per,source_path=str(path),source_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),scope_limit=d['scope_limit'])
def d6_gc_export(net,source_sha):
 plan=json.loads((base/'signature_d6-prepare.json').read_text());assert net in plan['networks'];out={}
 for c in (65,55):
  for arm in ('intact_off','q0.125'):
   p=base/f'd6_test_{net}_c{c:03d}_on'/f'MW_{net}_{arm}.npz';assert (p.parent/'EVALUATION_DONE.json').exists()
   with np.load(p) as z:
    meta=json.loads(str(z['meta']));assert meta['d6_ids']==plan['networks'][net]['capture_ids'];sp=z['d6_spikes_pre'];assert sp.shape==(256,820,len(meta['d6_ids'])) and np.isin(sp,(0,1)).all()
    dest=base/f'D6GC_{net}_c{c}_{arm}.npz';np.savez_compressed(dest,spikes=sp,ids=np.asarray(meta['d6_ids']),pred=z['pred'],lab=z['lab'],winrate=z['winrate'])
   out[f'{c}:{arm}']=dict(path=str(dest),sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),source_path=str(p),source_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
 payload=dict(net=net,files=out,plan_sha256=hashlib.sha256((base/'signature_d6-prepare.json').read_bytes()).hexdigest(),export_function_sha256=source_sha)
 (base/f'D6GC_{net}_MANIFEST.json').write_text(json.dumps(payload,indent=1));return payload

def d6_connectivity(net):
 import time
 sys.path.insert(0,str(Path.home()/'grid_20261112/schmitt_fig3_20261115'));import schmitt_fig3 as sch
 plan=json.loads((base/'signature_d6-prepare.json').read_text());row=plan['networks'][net];manifest=json.loads((base/f'D6GC_{net}_MANIFEST.json').read_text());assert manifest['plan_sha256']==hashlib.sha256((base/'signature_d6-prepare.json').read_bytes()).hexdigest()
 rng=np.random.default_rng(sch._seed(net));trials=[]
 for subset in row['subsets']:
  assert sorted(rng.choice(row['pool'],13,replace=False).tolist())==subset;trials.append(np.sort(rng.choice(256,128,replace=False)))
 out={};t0=time.monotonic()
 for c in (65,55):
  data={}
  for arm in ('intact_off','q0.125'):
   r=manifest['files'][f'{c}:{arm}'];p=Path(r['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
   with np.load(p) as z:data[arm]={k:z[k] for k in z.files}
  a,b=data['intact_off'],data['q0.125'];assert np.array_equal(a['ids'],b['ids']) and np.array_equal(a['lab'],b['lab']);common=np.flatnonzero((a['pred']==a['lab'])&(b['pred']==b['lab']));res={v:{arm:[] for arm in data} for v in ('correct_matched','all_trials','rate_matched')}
  for si,cells in enumerate(row['subsets']):
   ix=np.searchsorted(a['ids'],cells);assert np.array_equal(a['ids'][ix],cells)
   for variant in res:
    if variant=='correct_matched' and len(common)<128:continue
    tr=np.sort(np.random.default_rng(20261126+sch._seed(net)+si).choice(common,128,replace=False)) if variant=='correct_matched' else trials[si]
    X={arm:d['spikes'][tr,1:820][:,:,ix].transpose(0,2,1) for arm,d in data.items()}
    if variant=='rate_matched':
     X['intact_off'],X['q0.125']=sch.im._val1_thin(X['intact_off'],X['q0.125'],np.random.default_rng(20261126+10000*sch._seed(net)+si))
    for arm,x in X.items():
     y=sch.im.smoothed_spike_signal(x.transpose(2,0,1),fwhm_ms=5.).astype(np.float32)[420:670]
     r=sch.im.granger_causal_density(y.transpose(2,0,1),max_order=12);res[variant][arm].append({k:float(r[k]) for k in ('density','order','spectral_radius')})
   if (si+1)%10==0:print('D6 GC',net,c,si+1,'seconds',round(time.monotonic()-t0),flush=True)
  summary={}
  for variant,arms in res.items():
   valid=all(len(v)==40 and all(r['spectral_radius']<1 and np.isfinite(r['density']) for r in v) for v in arms.values());means={k:float(np.mean([r['density'] for r in v])) if v else None for k,v in arms.items()}
   summary[variant]=dict(status='QUALIFIED' if valid else ('INSUFFICIENT_CORRECT_TRIALS' if variant=='correct_matched' and len(common)<128 else 'UNQUALIFIED_VARIANT'),mean=means,delta=means['q0.125']-means['intact_off'] if valid else None,relative_delta=(means['q0.125']/means['intact_off']-1) if valid and means['intact_off']>0 else None)
  out[str(c)]=dict(common_correct_trials=int(len(common)),subsets=res,summary=summary,delay_rates={arm:dict(pyramidal=float(d['winrate'][:,1,0].mean()),pv=float(d['winrate'][:,1,1].mean())) for arm,d in data.items()})
 return dict(net=net,conditions=out,seconds=time.monotonic()-t0,manifest=manifest,estimator_owner=sch.im.__file__,estimator_sha256=hashlib.sha256(Path(sch.im.__file__).read_bytes()).hexdigest(),scope='functional Granger connectivity in fixed-weight models; not structural synaptic change')
def d6_gc_summary():
 plan=json.loads((base/'signature_d6-prepare.json').read_text());rows={};hashes={}
 for net in plan['networks']:
  p=base/f'signature_d6-gc_{net}.json';r=json.loads(p.read_text());assert r['net']==net and set(r['conditions'])=={'65','55'};rows[net]=r;hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
 summary={}
 for c in ('65','55'):
  summary[c]={}
  for variant in ('correct_matched','all_trials','rate_matched'):
   valid={n:r['conditions'][c]['summary'][variant] for n,r in rows.items() if r['conditions'][c]['summary'][variant]['status']=='QUALIFIED'}
   summary[c][variant]=dict(n_total=6,n_qualified=len(valid),status_by_network={n:r['conditions'][c]['summary'][variant]['status'] for n,r in rows.items()},relative_delta=l1_boot([v['relative_delta'] for v in valid.values()]) if valid else None,delta=l1_boot([v['delta'] for v in valid.values()]) if valid else None,positive=sum(v['delta']>0 for v in valid.values()),scope='full frozen cohort' if len(valid)==6 else 'qualified subset only; incomplete original cohort')
  summary[c]['delay_rate_pct_change']={pop:l1_boot([(r['conditions'][c]['delay_rates']['q0.125'][pop]/r['conditions'][c]['delay_rates']['intact_off'][pop]-1)*100 for r in rows.values()]) for pop in ('pyramidal','pv')}
 return dict(n_total=6,summary=summary,per_network=rows,source_hashes=hashes,total_cpu_seconds=sum(r['seconds'] for r in rows.values()),rate_window_s=.6,gc_window_s=.5,scope='functional Granger connectivity; fixed trained weights; not electrode-read validation; all subset/stationarity failures retained')
if __name__=='__main__':
 job=sys.argv[1]
 if job=='d6-gc-summary':out=d6_gc_summary()
 elif job=='d6-gc':out=d6_connectivity(sys.argv[2])
 elif job=='d6-extract':out=d6_extract(sys.argv[2])
 elif job=='d6-summary':out=d6_summarize(sys.argv[2])
 elif job=='d6-gate':out=d6_pilot_gate(sys.argv[2])
 elif job=='d6-audit':out=d6_identity_audit(sys.argv[2])
 elif job=='d6-prepare':out=d6_prepare()
 elif job=='d6-evaluate':out=d6_evaluate(*sys.argv[2:6])
 elif job=='mechanism-som':out=l1_som_comparison()
 elif job=='mechanism-trial-locked':out=l1_trial_locked()
 elif job=='mechanism-continuous':out=l1_continuous()
 elif job=='mechanism-extract':out=l1_extract(sys.argv[2],sys.argv[3] if len(sys.argv)>3 else None)
 elif job=='mechanism-analyze':out=l1_analyze(sys.argv[2:])
 else:out=held(job)
 out['scorer_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
 dest=Path(out['path'])/'EVALUATION_DONE.json' if job=='d6-evaluate' else base/(f'signature_{job}_{out["net"]}.json' if job in ('d6-audit','d6-gate','d6-gc') else (f'signature_{job}_{out["scope"]}.json' if job in ('d6-extract','d6-summary') else f'signature_{job}.json'))
 if 'PAPER1_SCORE_OUT' in os.environ:
  dest=Path(os.environ['PAPER1_SCORE_OUT'])
  with dest.open('x') as stream:json.dump(out,stream,indent=1,allow_nan=False)
 else:
  dest.with_suffix('.part').write_text(json.dumps(out,indent=1,allow_nan=False));dest.with_suffix('.part').replace(dest)
 print(job,'complete',flush=True)

















