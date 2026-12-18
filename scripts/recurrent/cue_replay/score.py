from pathlib import Path
import hashlib,json,socket,sys
from statistics import NormalDist
import numpy as np
D=Path('/var/tmp/alexdoran_ee_cue_replay_20261128')
A=Path('/var/tmp/alexdoran_routescan_seq2_20261116')
HOST=socket.gethostname().split('.')[0]
KEYS=('dprime','criterion','balanced','look','listen','wrong_stream','ignored_stronger','ignored_weaker','wrong_side_same_stream')
ARMS=('EE_off','healthy','EE_full','EE_cue')
def measure(z,ignored):
 p=z['pred']; lab=z['lab']; look=z['instructed_modality']==0; pl=p<2
 assert len(lab)==256 and np.array_equal(look,lab<2)
 hit,fa=[NormalDist().inv_cdf((pl[ix].sum()+.5)/(ix.sum()+1)) for ix in (look,~look)]
 la,li=[100*np.mean(p[ix]==lab[ix]) for ix in (look,~look)]
 sw=pl!=look; ig=p==ignored; side=(p!=lab)&~sw
 assert np.all(ig<=sw)
 # Criterion uses listen as signal, following the archived scoring convention.
 return dict(zip(KEYS,(hit-fa,.5*(hit+fa),.5*(la+li),la,li,100*sw.mean(),100*ig.mean(),100*(sw&~ig).mean(),100*side.mean())))
def host(archive_only):
 ignored=json.loads((D/'ignored_inputs.json').read_text())
 cells=sorted((p.parent.name[:-3] for p in A.glob('s*_EE/DONE')),key=lambda n:int(n[1:]))
 assert len(cells)=={'Sage1':14,'dl':7}[HOST]
 if not archive_only: assert {p.parent.name for p in D.glob('s*/PASS.json')}==set(cells), 'incomplete roster'
 out={}; archive_codes={'EE_off':'EE_untreated','healthy':'healthy','EE_full':'EE_UhH_EE'}
 for net in cells:
  truth=ignored[net]; targ=np.asarray(truth['actual'])
  assert truth['nominal']==truth['actual'] and not any(truth['ties'])
  row={}
  for arm in (ARMS[:3] if archive_only else ARMS):
   fp=A/(net+'_EE')/('MW_'+net+'_'+archive_codes[arm]+'.npz') if archive_only else D/net/('MW_'+net+'_'+arm+'.npz')
   with np.load(fp) as z:
    row[arm]=measure(z,targ)
    if arm=='healthy': healthy=z['pred']
    if arm=='EE_full': assert np.array_equal(healthy,z['pred'])
    if arm=='EE_cue': row['discordant_cue_vs_healthy']=int((z['pred']!=healthy).sum())
  out[net]=row
 fn=D/(('archive' if archive_only else 'checked')+'_'+HOST+'.json')
 fn.write_text(json.dumps(out,indent=2));print(fn,len(out))
def pool(archive_only):
 prefix='archive' if archive_only else 'checked'
 rows={}
 for host in ('dl','Sage1'):
  item=json.loads((D/(prefix+'_'+host+'.json')).read_text()); assert not rows.keys() & item.keys();rows.update(item)
 assert len(rows)==21
 nets=sorted(rows,key=lambda n:int(n[1:])); rng=np.random.default_rng(0); ix=rng.integers(0,21,(10000,21))
 def arr(arm,k): return np.asarray([rows[n][arm][k] for n in nets])
 def stat(x): return [float(np.median(x)),*np.percentile(np.median(x[ix],axis=1),[2.5,97.5]).tolist()]
 arms=ARMS[:3] if archive_only else ARMS
 result={'networks':nets,'absolute_medians':{arm:{k:float(np.median(arr(arm,k))) for k in KEYS} for arm in arms},
  'paired_vs_untreated':{arm:{k:stat(arr(arm,k)-arr('EE_off',k)) for k in KEYS} for arm in arms[1:]}}
 d=arr('healthy','dprime')-arr('EE_off','dprime')
 assert (d>0).all()
 if not archive_only:
  delta=arr('EE_cue','dprime')-arr('EE_off','dprime')
  result.update(positive=int((delta>0).sum()),at_least_half=int((delta>=d/2).sum()),median_fraction_restored=stat(delta/d),choices_cue_disagree_intact=sum(rows[n]['discordant_cue_vs_healthy'] for n in nets))
 (D/(prefix+'_summary.json')).write_text(json.dumps(result,indent=2))
 print(json.dumps(result))
if __name__=='__main__':
 mode=sys.argv[1]; (host if mode=='host' else pool)(len(sys.argv)>2 and sys.argv[2]=='archive')

