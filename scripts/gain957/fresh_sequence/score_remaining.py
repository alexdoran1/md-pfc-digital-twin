from pathlib import Path
from fractions import Fraction
from collections import Counter
import hashlib,io,json,sys,tarfile
import numpy as np
sys.path.insert(0,str(Path.home()/'remote-work/ZFINAL_20261001/scripts/OUTPUT'))
sys.path.insert(0,'/var/tmp/alexdoran_qtr_20261125/scorer' if Path('/var/tmp/alexdoran_qtr_20261125/scorer/canon_verdict.py').is_file() else '/var/tmp/alexdoran_pvee_20261124/scorer')
import canon_verdict as cv
from validate_clock import validate
base=Path(__file__).resolve().parent
roster=Path('/tmp/f3rep_20261122/O/sweep_roster.txt')
nets=sorted(l.split()[0] for l in roster.read_text().splitlines() if l.split()[2]!='-')
assert len(nets)==len(set(nets))==23 and cv.B16_NBOOT==10000
metrics=('dprime','balanced','look','listen')
def boot(v):
 x=np.asarray(v,float);assert x.shape==(23,) and np.isfinite(x).all()
 m,ci=cv._b16_boot(x);return [m,*ci]
def score(z,ix):
 p,l=z['pred'][ix],z['lab'][ix];g=l//2
 assert np.array_equal(g,z['instructed_modality'][ix]) and len(set(g))==2
 a=[100*(p[g==j]==l[g==j]).mean() for j in (0,1)]
 return np.array([cv.b16_sdt(p,l)[0],np.mean(a),*a],float)
def choose(z):
 p,l=z['pred'][:128],z['lab'][:128];g=l//2
 return sum(Fraction(int((p[g==j]==l[g==j]).sum()),int((g==j).sum())) for j in (0,1))
def summary(rows):
 return {k:boot(np.asarray(rows)[:,i]) for i,k in enumerate(metrics)}
def clock_dir(n,s):
 stage='pilot' if n in ('s1001','s1003') else 'roster'
 return base/f'abs130_{stage}_{n}_{s}'
def zarm(d,n,a):return np.load(d/f'MW_{n}_{a}.npz',allow_pickle=False)
def meta(z):return json.loads(str(z['meta']))
def valid_health(z):
 for k in ('g','winrate','curr','resid','lfpe','lfpm'):
  if not np.isfinite(z[k]).all():raise ValueError('nonfinite '+k)
 assert z['winrate'].shape==(256,4,6) and np.all(z['winrate']>=0)
def clock():
 arms=('off','q25','q50','q100','cue');data={};picks={};absrefs=[]
 for n in nets:
  data[n]={}
  for s in ('gain_half','healthy'):
   d=clock_dir(n,s);validate(d,n in ('s1001','s1003'))
   a={k:zarm(d,n,k) for k in arms}
   for z in a.values():valid_health(z)
   if s=='gain_half':
    picks[n]=max(arms[:4],key=lambda k:choose(a[k]))
    absrefs.append(score(a['cue'],slice(None))-score(a['off'],slice(None)))
   data[n][s]={k:score(z,slice(128,256)).tolist() for k,z in a.items()}
   data[n][s]['pick']=data[n][s][picks[n]]
   for z in a.values():z.close()
 results={}
 for s in ('gain_half','healthy'):
  results[s]={}
  for arm in (*arms,'pick'):
   z=np.array([data[n][s][arm] for n in nets])
   result={'absolute':summary(z)}
   for ref in ('off','cue'):
    dx=z-np.array([data[n][s][ref] for n in nets]);result['vs_'+ref]=summary(dx)
    result['vs_'+ref+'_counts']={'dprime_improved':int(sum(dx[:,0]>0)),'lost_five_points':int(sum(dx[:,1]<=-5)),'gained_five_points':int(sum(dx[:,1]>=5))}
   results[s][arm]=result
 return dict(order=metrics,units='dprime then percentage points; median, lower 95%, upper 95%',networks=nets,seeds=[95700000,95700001,95700002,95700003],split=[128,128],source_control_256=summary(absrefs),picks=picks,pick_counts=dict(Counter(picks.values())),summary=results,by_network=data)
def hold_gate(n,pilot,score_arms=False,hold_dir=None,reference_dir=None):
 d=hold_dir or base/f'hold_{"pilot" if pilot else "roster"}_{n}'
 assert json.loads((d/'exit.json').read_text())['exit']==0
 z={a:zarm(d,n,a) for a in (('F','U','B','SF','SU') if pilot else ('F','U','B'))}
 a=reference_dir or clock_dir(n,'gain_half')
 for new,old in [('F','off'),('U','cue')]:
  with zarm(a,n,old) as ref:
   for k in ('pred','lab','tc','instructed_modality','g','gcell','winrate','cnt','curr'):
    assert np.array_equal(z[new][k],ref[k]),(n,new,k,'archive identity')
   assert meta(z[new])['md_hz']==meta(ref)['md_hz']
 for k in z:
  v=z[k];valid_health(v)
  assert all(np.array_equal(v[q],z['F'][q]) for q in ('lab','instructed_modality','tc','cue'))
 for a in (('B','F'),('SF','F'),('SU','U')) if pilot else (('B','F'),):
  held,donor=a;v=z[held];w=z[donor]
  assert int(v['K_trial_steps_checked'])==820*256 and np.array_equal(v['K_vector_max_abs_error'],[0.0,0.0]), (n,held,'full-vector')
  assert np.array_equal(v['gainpat'][1:3],[820*4,4]) and v['gp_Emean'].shape==(256,820)
  for q in ('gp_Emean','gp_Espread','g','gcell'):
   assert np.array_equal(v[q],w[q]),(n,held,q)
 for k in ('q_u','path','stim_unfiltered','kick_intended','kick_deliverable_ub','clipped_fraction_ub'):
  assert meta(z['B'])[k]==meta(z['U'])[k],(n,'pulse delivery',k)
 if pilot:
  for held,donor in [('SF','F'),('SU','U')]:
   for k in ('pred','lab','tc','cue','ctxhl','instructed_modality','cnt','curr','resid','g','gcell','winrate','stp','lfpe','lfpm','exc','inh'):
    assert np.array_equal(z[held][k],z[donor][k]),(n,held,k,'self replay')
 seconds=json.loads((d/'exit.json').read_text())['seconds']
 if pilot:assert meta(z['U'])['md_hz']>meta(z['F'])['md_hz'],(n,'printed pulse direction')
 audit={'trial_steps':int(z['B']['K_trial_steps_checked']),'full_vector_and_offtarget_max_abs_error':z['B']['K_vector_max_abs_error'].tolist(),'gain_hook_calls_per_four_batches':int(z['B']['gainpat'][1]),'command_q_U_B':[meta(z[a])['q_u'] for a in ('U','B')],'intended_kick_U_B':[meta(z[a])['kick_intended'] for a in ('U','B')],'source_control_matches':True,'two_self_replays_passed':True if pilot else None}
 if not score_arms:
  for v in z.values():v.close()
  return dict(seconds=seconds,audit=audit)
 scores={a:score(v,slice(None)).tolist() for a,v in z.items()}
 halves={a:((score(v,slice(0,128))+score(v,slice(128,256)))/2).tolist() for a,v in z.items()}
 rates={a:{'MD_Hz':meta(v)['md_hz'],'delay_Hz_E_PV_SOM_VIP_MD1_MD2':v['winrate'][:,1].mean(0,dtype=float).tolist()} for a,v in z.items()}
 for v in z.values():v.close()
 return dict(scores=scores,half_averaged=halves,rates=rates,seconds=seconds,audit=audit)
def hold():
 data={n:hold_gate(n,n in ('s1001','s1003'),score_arms=True) for n in nets}
 mat=lambda a:np.array([data[n]['scores'][a] for n in nets]);F,U,B=[mat(a) for a in ('F','U','B')]
 dx={'U_minus_F':U-F,'U_minus_B':U-B,'B_minus_F':B-F,'half_benefit':(U-B)-.5*(U-F)}
 half=lambda a:np.array([data[n]['half_averaged'][a] for n in nets]);f,u,b=[half(a) for a in ('F','U','B')]
 hdx={'U_minus_F':u-f,'U_minus_B':u-b,'B_minus_F':b-f,'half_benefit':(u-b)-.5*(u-f)}
 x=hdx['U_minus_F']; draws=np.random.default_rng(20261118).integers(len(nets),size=(2000,len(nets)))
 original=np.vstack((np.median(x,axis=0),np.percentile(np.median(x[draws],axis=1),[2.5,97.5],axis=0))).T
 assert list(np.round(original[0],3))==[.534,.239,.793] and list(np.round(original[1],2))==[8.14,4.87,12.26],original
 healthy=[]
 for n in nets:
  d=clock_dir(n,'healthy')
  with zarm(d,n,'off') as f,zarm(d,n,'cue') as t:healthy.append(score(t,slice(None))-score(f,slice(None)))
 return dict(order=metrics,cohort=nets,units='dprime then percentage points; median, lower 95%, upper 95%',summary={k:summary(v) for k,v in dx.items()},printed_reference_original_2000={k:original[i].tolist() for i,k in enumerate(metrics)},half_averaged_10000={k:summary(v) for k,v in hdx.items()},absolute={k:summary(mat(k)) for k in ('F','U','B')},original_intact=summary(healthy),by_network=data)
FRESH_SEED=97526000
fresh=base/f'lane4_gain_seq{FRESH_SEED}'
def fresh_dir(n,s=None,coh=65):
 stage='pilot' if n in ('s1001','s1003') and coh==65 else 'roster'
 return fresh/(f'abs130_{stage}_{n}_{s}_seq{FRESH_SEED}_p{coh}' if s else f'hold_{stage}_{n}_seq{FRESH_SEED}')

def fresh_gates():
 gate={}
 for n in ('s1001','s1003'):
  gate[n]={}
  for state in ('gain_half','healthy'):
   d=fresh_dir(n,state); gate[n][state]=validate(d,True)
   for path in d.glob('MW_*.npz'):
    with np.load(path,allow_pickle=False) as arm:valid_health(arm)
   gate[n][state]['finite_gain_currents_rates_and_fields']=True
  gate[n]['gain_hold']=hold_gate(n,True,hold_dir=fresh_dir(n),reference_dir=fresh_dir(n,'gain_half'))
 return gate

def contrast_stats(dx):
 stats=summary(dx)
 stats['dprime_improved']=[n for n,x in zip(nets,dx[:,0]) if x>0]
 stats['balanced_improved']=[n for n,x in zip(nets,dx[:,1]) if x>0]
 stats['lost_five_balanced_points']=[n for n,x in zip(nets,dx[:,1]) if x<=-5]
 return stats

def fresh_result(task):
 records={}
 files={}
 def inventory(d):
  assert json.loads((d/'command.json').read_text())['env']['MW_SEED0']==str(FRESH_SEED)
  for f in [d/'command.json',d/'exit.json',*sorted(d.glob('MW_*.npz'))]:
   files[str(f.relative_to(fresh))]=hashlib.sha256(f.read_bytes()).hexdigest()
 if task=='seq2hold':
  for n in nets:
   d=fresh_dir(n)
   records[n]=hold_gate(n,n in ('s1001','s1003'),score_arms=True,hold_dir=d,reference_dir=fresh_dir(n,'gain_half'))
   inventory(d)
  F,U,B=[np.array([records[n]['scores'][arm] for n in nets]) for arm in ('F','U','B')]
  dx={'U_minus_F':U-F,'U_minus_B':U-B,'B_minus_F':B-F,'half_benefit':(U-B)-.5*(U-F)}
  stats={key:contrast_stats(value) for key,value in dx.items()}
  stats['positive_benefit_and_gain_dependence']=[stats[key]['dprime'][1]>0 for key in ('U_minus_F','U_minus_B')]
  stats['removed_at_least_half_lower_bound_positive']=stats['half_benefit']['dprime'][1]>0
 else:
  pick_source=(base/'clock_results.json').read_bytes()
  assert hashlib.sha256(pick_source).hexdigest()=='18093ce56d0cd38fe58454c9780013e86b2f3717cd27acc22a1bc46924d3c85b'
  selected=json.loads(pick_source);assert selected['networks']==nets
  picks=selected['picks']
  coherence=(65,) if task=='seq2dose' else (55,65,80)
  for n in nets:
   records[n]={}
   for coh in coherence:
    records[n][coh]={}
    for state in ('gain_half','healthy'):
     d=fresh_dir(n,state,coh)
     validate(d,n in ('s1001','s1003') and coh==65)
     arms=['off','q100'] if coh!=65 else ['off','q25','q50','q100','cue']
     data={}
     with zarm(d,n,'off') as off:
      ids=[off[k] for k in ('lab','tc','instructed_modality')]
     if state=='gain_half':
      state_ids=ids
      if coh==coherence[0]: first_ids=ids
      assert np.array_equal(first_ids[2],ids[2]),(n,state,coh,'instruction IDs across coherences')
     else:
      assert all(np.array_equal(v,w) for v,w in zip(state_ids,ids)),(n,coh,'healthy-lesion pairing')
     for arm in arms:
      with zarm(d,n,arm) as z:
       valid_health(z)
       assert all(np.array_equal(z[k],v) for k,v in zip(('lab','tc','instructed_modality'),ids))
       data[arm]=score(z,slice(128,256)).tolist()
     if task=='seq2dose':data['pick']=data[picks[n]]
     records[n][coh][state]=data
     inventory(d)
  def matrix(coh,state,arm): return np.array([records[n][coh][state][arm] for n in nets])
  if task=='seq2dose':
   stats={state:{a:contrast_stats(matrix(65,state,a)-matrix(65,state,'off')) for a in ('q25','q50','q100','pick')} for state in ('gain_half','healthy')}
   stats['frozen_picks']=picks
   stats['picks_source_sha256']=hashlib.sha256((base/'clock_results.json').read_bytes()).hexdigest()
  else:
   stats={}
   for coh in coherence:
    F,U,H,I=[matrix(coh,st,arm) for st,arm in [('gain_half','off'),('gain_half','q100'),('healthy','off'),('healthy','q100')]]
    deficit=np.sum(H[:,1]-F[:,1]);assert deficit>0,(coh,'pooled accuracy deficit')
    stats[coh]={'state_medians':{key:summary(m) for key,m in zip(('gain_off','gain_full','intact_off','intact_full'),(F,U,H,I))},
               'paired_benefit':contrast_stats(U-F),'residual_to_intact':contrast_stats(U-H),'intact_change':contrast_stats(I-H),
               'pooled_recovery':float(np.sum(U[:,1]-F[:,1])/deficit)}
 return dict(task=task,seed=FRESH_SEED,order=metrics,trial_mask='all 256' if task=='seq2hold' else 'original last 128 (indices 128:256)',nets=nets,
             summary=stats,by_network=records,raw_sha256=files,
             scorer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),metric_owner_sha256=hashlib.sha256(Path(cv.__file__).read_bytes()).hexdigest())
if __name__=='__main__':
 task=sys.argv[1]
 if task in ('seq2gate','seq2dose','seq2hold','seq2curve'):
  output=fresh/(task+'_results.json')
  assert not output.exists(),output
  out=fresh_gates() if task=='seq2gate' else fresh_result(task)
  tmp=output.with_suffix('.part');tmp.write_text(json.dumps(out,indent=1,allow_nan=False));tmp.replace(output);print(output,flush=True)
 elif task=='checkhold':
  for n in sys.argv[2:]:print(n,hold_gate(n,True)['seconds'],flush=True)
 else:
  assert task in ('clock','hold')
  output=base/(task+'_results.json');assert not output.exists()
  out=(clock if task=='clock' else hold)()
  out['scorer_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
  out['metric_owner_sha256']=hashlib.sha256(Path(cv.__file__).read_bytes()).hexdigest()
  out['reference_archive_sha256']=hashlib.sha256((base/'references957.tgz').read_bytes()).hexdigest()
  output.with_suffix('.part').write_text(json.dumps(out,indent=1,allow_nan=False))
  output.with_suffix('.part').replace(output);print(output,flush=True)
