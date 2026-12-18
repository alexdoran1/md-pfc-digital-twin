from pathlib import Path
from fractions import Fraction
from collections import Counter
import hashlib, json, os, sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import canon_verdict as cv
from validate_clock import validate
base = Path(os.environ["PAPER1_GAIN_ARCHIVE"])
archive = Path(__file__).resolve().parents[2] / "data/archived/gain957"
roster = archive / "sweep_roster.txt"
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
def hold_gate(n,pilot,score_arms=False):
 d=base/f'hold_{"pilot" if pilot else "roster"}_{n}'
 assert json.loads((d/'exit.json').read_text())['exit']==0
 z={a:zarm(d,n,a) for a in (('F','U','B','SF','SU') if pilot else ('F','U','B'))}
 a=clock_dir(n,'gain_half')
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

def check_pilot(net):
    expected = json.loads((archive / "clock_results.json").read_text())
    clock_count = 0
    for state in ("gain_half", "healthy"):
        directory = clock_dir(net, state)
        validate(directory, True)
        arms = expected["by_network"][net][state]
        for arm in ("off", "q25", "q50", "q100", "cue"):
            with zarm(directory, net, arm) as record:
                np.testing.assert_array_equal(score(record, slice(128, 256)), arms[arm])
            clock_count += len(metrics)
    actual_hold = hold_gate(net, True, score_arms=True)
    expected_hold = json.loads((archive / "hold_results.json").read_text())["by_network"][net]
    assert actual_hold == expected_hold, net
    return {"network": net, "clock_score_values": clock_count, "clock_score_max_abs_error": 0.0,
            "hold_scores_and_audit_identical": True, "hold_trial_steps": actual_hold["audit"]["trial_steps"]}

if __name__=="__main__":
 task=sys.argv[1]
 if task=="check-pilot":
  print(json.dumps(check_pilot(sys.argv[2]), sort_keys=True))
 elif task=="checkhold":
  for n in sys.argv[2:]:print(n,hold_gate(n,True)['seconds'],flush=True)
 else:
  assert task in ('clock','hold')
  output=Path(sys.argv[2]);assert not output.exists()
  out=(clock if task=='clock' else hold)()
  out['scorer_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
  out['metric_owner_sha256']=hashlib.sha256(Path(cv.__file__).read_bytes()).hexdigest()
  out['reference_archive_sha256']=hashlib.sha256((archive/'references957.tgz').read_bytes()).hexdigest()
  output.with_suffix('.part').write_text(json.dumps(out,indent=1,allow_nan=False))
  output.with_suffix('.part').replace(output);print(output,flush=True)
