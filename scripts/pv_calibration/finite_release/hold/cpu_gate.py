from pathlib import Path
import os, ast, math, sys, textwrap, hashlib
from types import SimpleNamespace as S
import numpy as np, torch
r=Path('/var/tmp/alexdoran_paper1_l4_pvseq_20261126/D4_FINITE_RELEASE_HOLD');p=r/'src';sys.path.insert(0,str(p))
import mechwire_core as core
base=Path.home()/'b12_b15_20261123/mdrel_source_20261125'
def fn(path,name,glob):
 s=path.read_text();tree=ast.parse(s);n=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==name)
 exec(compile(ast.fix_missing_locations(ast.Module(body=[n],type_ignores=[])),str(path),'exec'),glob);return glob[name]
path='model_override/norse_lif_rnn.py'
obscope=dict(B=2,n_md=2,TSUB=3,_jb=0,MDCOND_EREV=-.025,cur={'d4_calls':0,'d4_obs':torch.full((3,2,3),float('nan'))})
observer=fn(p/'mechwire_core.py','observe_d4',obscope)
f=fn(base/path,'_apply_md_inhibition',dict(torch=torch,math=math));m=fn(p/path,'_apply_md_inhibition',dict(torch=torch,math=math))
model=S(training=False,n_md=2,n_rnn=4,v_rest=-.02,alpha_mem_heterogeneous=None,alpha_mem=.07,_mw_d4_observe=observer)
for k in range(3):
 v=torch.arange(12,dtype=torch.float32).reshape(2,6)/50+k/4;drive=(torch.zeros(2,2)+k/4,-.025)
 assert torch.equal(m(model,v,drive),f(model,v,drive))
obs=obscope['cur']['d4_obs'];assert torch.equal(obs[0,0],torch.tensor([0.,.25,.5])) and torch.all(obs[2]==0) and obs[1,:,:].isfinite().all() and obs[1,0,2]<obs[1,0,1]
print('identical original voltage outputs at zero and two doses; CMD and realised membrane current observers verified')
class Stub:pass
ob=Stub();ob._orig='base'
net=S(l_gain_min=.3,l_gain_max=2.0)
gp=core.GainPat(net,torch,'cpu',4,3,ob);gp.cgr='test';gp.spec={'W':{'mode':'rec'},'B':{'mode':'K','donor':'W'}}
stored={}
for l in ['W','B']:
 gp.begin(l);gp.batch(0,3,2)
 for i in range(3):
  ref=torch.arange(8).reshape(2,4).float()*.05+1+i/20.
  out=gp(ref if l=='W' else ref*.5);assert torch.equal(ref,out)
 gp.batch_end();out={};gp.end(out);stored[l]=out
assert np.array_equal(stored['W']['d4_donor_sha256'],stored['B']['d4_donor_sha256']) and list(stored['B']['d4_k_check'])==[24,0.]
print('tiny true full-cell W/K replay 24/24 identical and digest equal')
def generator(src):
 s=src.read_text();a=s.index('    # [MDREL 2026-11-25 v2');b=s.index('    @contextlib.contextmanager',a);return textwrap.dedent(s[a:b])
org=generator(base/'mechwire_core.py');assert generator(p/'mechwire_core.py')==org
scope=dict(os=os,torch=torch,np=np,NB=4,B=64,TSUB=820,dt=20,sub=10,devc='cpu',MDCOND_EREV=-.025)
os.environ.update(MW_MDREL='U:1;B:1;R0:0',MW_MDREL_MATCHMEAN='0.189')
exec(org,scope);g=scope['MDREL_G'];assert torch.equal(g['U'],g['B']) and not g['R0'].any()
print('U/B commands identical over 209920 points; carried finite-release generator identical to signed C42')
