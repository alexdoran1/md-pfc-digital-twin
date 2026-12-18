from pathlib import Path
import numpy as np,json,tarfile,hashlib,sys
base=Path('/var/tmp/alexdoran_paper1_finish_20261126')
def validate(d,pilot):
 _,stage,n,state=d.name.split('_',3)
 state=state.split('_seq')[0]
 command=json.loads((d/'command.json').read_text())
 seed=int(command['env']['MW_SEED0'])
 assert seed in (95700000,97526000)
 args=command['args'];coh=float(args[args.index('--pcoh_conflict')+1]) if '--pcoh_conflict' in args else .65
 assert coh in (.55,.65,.80)
 s=state
 def z(arm):return np.load(d/f'MW_{n}_{arm}.npz',allow_pickle=False)
 def meta(a):return json.loads(str(a['meta']))
 ex=json.loads((d/'exit.json').read_text());assert ex['exit']==0
 if seed==95700000:
  with tarfile.open(base/'references957.tgz','r:gz') as file:
   import io
   for arm in ('off','cue'):
    name=f'{n}_{s}/{arm}.npz';buf=io.BytesIO(file.extractfile(name).read())
    with np.load(buf,allow_pickle=False) as ref,z(arm) as a:
     assert all(np.array_equal(a[k],ref[k]) for k in ('pred','lab','tc','instructed_modality')), (n,s,arm,'reference choices')
     assert np.array_equal(a['g'].mean(1),ref['g']), (n,s,arm,'gain')
     assert meta(ref)['md_hz']==meta(a)['md_hz'], (n,s,arm,'MD Hz')
 with z('off') as a:
  hz=meta(a)['md_hz'];small=None
  assert a['pred'].shape==(256,) and np.array_equal(a['lab']//2,a['instructed_modality'])
  if pilot and coh==.65:
   with z('zero') as zero:
    assert set(a.files)==set(zero.files)
    assert all(np.array_equal(a[k],zero[k],equal_nan=True) for k in a.files if k!='meta')
  for arm,strength in [('q25',.25),('q50',.5),('q100',1)]:
   if coh!=.65 and arm!='q100': continue
   with z(arm) as b:
    m=meta(b);assert m['abs130_clock_events']==54580 and m['abs130_pfc_command']==0 and m['clipped_fraction_ub']==0 and m['q_u']>0
    assert abs(m['abs130_amp']-.0459134615957737*strength)<1e-8 and np.isfinite(m['md_hz'])
    for k in ('lab','tc','instructed_modality','cue'):assert np.array_equal(b[k],a[k])
    for k in ('g','rates','pred'): 
     if k in b:assert np.all(np.isfinite(b[k]))
    if arm=='q25':small=m['md_hz']
  if pilot and coh==.65:assert small>hz,(n,s,'smallest')
 return dict(net=n,state=s,seed=seed,coherence=coh,off_hz=hz,small_hz=small,seconds=ex['seconds'])
if __name__=='__main__':
 for d in sorted(base.glob(sys.argv[1])):print(json.dumps(validate(d,'_pilot_' in d.name)))
