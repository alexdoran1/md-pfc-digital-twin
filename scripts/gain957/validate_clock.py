from pathlib import Path
import json, os, sys, tarfile
import numpy as np

base = Path(os.environ["PAPER1_GAIN_ARCHIVE"])
references = Path(__file__).resolve().parents[2] / "data/archived/gain957/references957.tgz"
def validate(d,pilot):
 _,stage,n,s=d.name.split('_',3)
 def z(arm):return np.load(d/f'MW_{n}_{arm}.npz',allow_pickle=False)
 def meta(a):return json.loads(str(a['meta']))
 ex=json.loads((d/'exit.json').read_text());assert ex['exit']==0
 with tarfile.open(references,'r:gz') as file:
  import io
  for arm in ('off','cue'):
   name=f'{n}_{s}/{arm}.npz';buf=io.BytesIO(file.extractfile(name).read())
   with np.load(buf,allow_pickle=False) as ref,z(arm) as a:
    assert all(np.array_equal(a[k],ref[k]) for k in ('pred','lab','tc','instructed_modality')), (n,s,arm,'reference choices')
    assert np.array_equal(a['g'].mean(1),ref['g']), (n,s,arm,'gain')
    assert meta(ref)['md_hz']==meta(a)['md_hz'], (n,s,arm,'MD Hz')
 with z('off') as a:
  hz=meta(a)['md_hz']
  if pilot:
   with z('zero') as zero:
    assert set(a.files)==set(zero.files)
    assert all(np.array_equal(a[k],zero[k],equal_nan=True) for k in a.files if k!='meta')
  for arm,strength in [('q25',.25),('q50',.5),('q100',1)]:
   with z(arm) as b:
    m=meta(b);assert m['abs130_clock_events']==54580 and m['abs130_pfc_command']==0 and m['clipped_fraction_ub']==0 and m['q_u']>0
    assert abs(m['abs130_amp']-.0459134615957737*strength)<1e-8 and np.isfinite(m['md_hz'])
    for k in ('lab','tc','instructed_modality','cue'):assert np.array_equal(b[k],a[k])
    for k in ('g','rates','pred'): 
     if k in b:assert np.all(np.isfinite(b[k]))
    if arm=='q25':small=m['md_hz']
  if pilot:assert small>hz,(n,s,'smallest')
 return dict(net=n,state=s,off_hz=hz,small_hz=small,seconds=ex['seconds'])
if __name__=='__main__':
 for d in sorted(base.glob(sys.argv[1])):print(json.dumps(validate(d,'_pilot_' in d.name)))
