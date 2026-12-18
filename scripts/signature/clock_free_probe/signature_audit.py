from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


def d2_recount(score_path,audit_path):
 """Recount all aggregates and refit held-network predictions from saved model features."""
 from sklearn.preprocessing import StandardScaler
 score_path=Path(score_path);audit_path=Path(audit_path)
 if not score_path.is_file():raise FileNotFoundError('Embargo: terminal D2 owner score is not complete')
 root=score_path.parent;owner_path=Path(__file__).with_name('clock_probe_score.py');roster_path=root/'C86_D2_ROSTER_20261126.json'
 assert score_path.resolve()==(root/'C86_D2_SCORE_20261126.json').resolve() and audit_path.resolve()==(root/'C86_D2_PREDICTIONS_20261126.npz').resolve()
 assert audit_path.is_file(),'Embargo: complete prediction audit is missing'
 owner_sha='6fd481576a604ac45978b107bce958a5d2adf9181854c4397e67ac2ec48a2c74'
 assert hashlib.sha256(owner_path.read_bytes()).hexdigest()==owner_sha
 assert hashlib.sha256(roster_path.read_bytes()).hexdigest()=='9217f7a9444263d84098c03892a24f88c1d17a8686592e7e06be1609597fed19'
 roster=json.loads(roster_path.read_text());states=('E','G','H','P');expected_cells={f'{n}:{s}' for n,r in roster.items() for s in states if s!='G' or r['G']!='-'}
 d=json.loads(score_path.read_text());cells=d['cells'];assert len(cells)==63 and set(cells)==expected_cells and d['scorer_sha256']==owner_sha
 ids=sorted({c.split(':')[0] for c in cells});assert len(ids)==16 and tuple(d['state_order'])==states
 checks=[]
 def same(a,b,label):
  if isinstance(a,dict):
   assert a.keys()==b.keys(),label
   for k in a:same(a[k],b[k],label+'/'+k)
  elif isinstance(a,(list,tuple)):assert np.allclose(a,b,rtol=1e-12,atol=1e-12,equal_nan=False),label
  elif isinstance(a,(float,int,bool)):assert np.isclose(a,b,rtol=1e-12,atol=1e-12),label
  else:assert a==b,label
  checks.append(label)
 def estimate(v):
  v=np.asarray(v);ix=np.random.default_rng(20261126).integers(len(v),size=(10000,len(v)))
  return dict(mean=float(v.mean()),median=float(np.median(v)),ci95=np.quantile(v[ix].mean(1),[.025,.975]).tolist())
 rebuilt={}
 for key,r in d['results'].items():
  assert sorted(r['per_network'])==ids
  four=np.asarray([r['per_network'][n]['four'] for n in ids]);binary=np.asarray([r['per_network'][n]['binary'] for n in ids])
  assert four.shape==(16,4,4) and binary.shape==(16,2,2) and (four>=0).all() and (binary>=0).all()
  expected=np.asarray([[cells[f'{n}:{s}']['pairs']*cells[f'{n}:{s}']['lanes'] if f'{n}:{s}' in cells else 0 for s in states] for n in ids])
  assert np.array_equal(four.sum(2),expected) and np.array_equal(binary.sum(2),expected[:,:2]),key
  keep=(expected[:,:2]>0).all(1);assert keep.sum()==15
  recall4=np.divide(four.diagonal(axis1=1,axis2=2),expected,out=np.full((16,4),np.nan),where=expected>0)
  recall2=binary[keep].diagonal(axis1=1,axis2=2)/expected[keep,:2]
  rb=dict(binary_GE=estimate(recall2.mean(1)),four_state_GE=estimate(recall4[keep,:2].mean(1)))
  for endpoint,values in (('binary_GE',recall2.mean(1)),('four_state_GE',recall4[keep,:2].mean(1))):
   rb[endpoint]['per_net']=dict(zip(np.asarray(ids)[keep],values.tolist()));same(rb[endpoint],r[endpoint],key+'/'+endpoint)
  same(dict(zip(states[:2],recall2.mean(0).tolist())),r['binary_GE_correct_recall'],key+'/binary_recalls')
  same(dict(zip(states,np.nanmean(recall4,axis=0).tolist())),r['four_state_equal_network_recall'],key+'/four_recalls')
  same(four.sum(0).tolist(),r['four_state_total'],key+'/four_counts');same(expected.sum(0).tolist(),r['four_state_state_n'],key+'/state_n')
  same(binary[keep].sum(0).tolist(),r['binary_total_paired'],key+'/binary_counts');same(15,r['paired_networks'],key+'/paired_n');rebuilt[key]=rb
 for key,v in d['primary'].items():
  r=rebuilt[key];same(dict(binary_GE=r['binary_GE']['mean'],four_state_GE=r['four_state_GE']['mean'],binary_threshold_met=r['binary_GE']['mean']>=.8,four_state_GE_threshold_met=r['four_state_GE']['mean']>=.8),v,'primary/'+key)
 for key,v in d['paired_active_minus_controls'].items():
  fit,family,endpoint,control=key.split(':');active=rebuilt[f'response:0.5:{fit}:{family}'][endpoint]['per_net'];other=rebuilt[f'{control[6:]}:0.5:{fit}:{family}'][endpoint]['per_net']
  e=estimate([active[n]-other[n] for n in sorted(active)]);same(dict(mean=e['mean'],ci95=e['ci95'],n=len(active)),v,'contrast/'+key)
 with np.load(audit_path,allow_pickle=False) as a:
  assert str(a['scorer_sha256'])==d['scorer_sha256'] and tuple(a['class_order'])==states
  nets=a['network'];truth=a['state'];folds=a['fold_networks'];assert folds.tolist()==ids
  assert np.array_equal(a['test_mask'],folds[:,None]==nets) and np.array_equal(a['train_mask'],folds[:,None]!=nets)
  assert set(a['source_cells'])==set(cells)
  for cell,sha in zip(a['source_cells'],a['source_sha256']):assert sha==cells[cell]['sha256']
  for cell,r in cells.items():
   n,s=cell.split(':');take=(nets==n)&(truth==s);count=r['pairs']*r['lanes'];assert take.sum()==count
   assert np.array_equal(a['chain'][take],np.arange(count)%4) and np.array_equal(a['block'][take],np.arange(count)//4)
  refits={}
  for mode in ('response','listening','off_off','settled','unblanked'):
   x=a[f'{mode}__train_features'];z=a[f'{mode}__test_features'];assert x.shape==z.shape==(len(truth),9) and np.isfinite(x).all() and np.isfinite(z).all()
   original=[0,1,2,3] if mode=='listening' else [5,6,7,8];second=[4,1,2,3] if mode=='listening' else [4,6,7,8]
   for family in ('four_features','two_stage'):
    saved=a[f'{mode}__{family}__predictions'];assert saved.shape==(len(truth),2);total=0
    for n in ids:
     tr=nets!=n;te=~tr;y=truth[tr];xt=x[tr];zt=z[te];ge=np.isin(y,('E','G'));nonpv=y!='P'
     def fit(mask,cols,labels):
      scaler=StandardScaler().fit(xt[mask][:,cols]);lda=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto',priors=np.repeat(1/len(np.unique(labels)),len(np.unique(labels)))).fit(scaler.transform(xt[mask][:,cols]),labels)
      return lda.predict(scaler.transform(zt[:,cols]))
     cols=original if family=='four_features' else second;bp=fit(ge,cols,y[ge])
     if family=='four_features':fp=fit(np.ones(len(y),bool),original,y)
     else:
      fp=fit(nonpv,second,y[nonpv]);fp[fit(np.ones(len(y),bool),[1],np.where(nonpv,'other','pv'))=='pv']='P'
     assert np.array_equal(np.column_stack((bp,fp)),saved[te]),(mode,family,n,'prediction mismatch');total+=int(te.sum())
     owner=d['results'][f'{mode}:0.5:matched_noise_fit:{family}']['per_network'][n];labels=truth[te]
     conf=lambda pred,classes:np.asarray([[np.count_nonzero((labels==s)&(pred==p)) for p in classes] for s in classes])
     assert np.array_equal(conf(fp,states),owner['four']) and np.array_equal(conf(bp,states[:2]),owner['binary'])
    refits[f'{mode}:{family}']=total
 return dict(status='MATCHED', variants=len(rebuilt), comparison_nodes=len(checks), primary=d['primary'],
             paired_active_minus_controls=d['paired_active_minus_controls'], primary_prediction_rows_refitted=refits,
             scope='Saved simulated features and counts. No waveform or recording-calibrated noise regeneration.')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('Usage: signature_audit.py D2_SCORE.json D2_PREDICTIONS.npz')
    print(json.dumps(d2_recount(*sys.argv[1:]), indent=2, allow_nan=False))
