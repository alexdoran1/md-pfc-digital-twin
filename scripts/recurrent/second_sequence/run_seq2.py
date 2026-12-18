"""Sequence-2 orchestration only. Each command calls its original frozen evaluator."""
import json, os, subprocess, sys
from pathlib import Path
from hashlib import sha256
from time import time
base = Path(__file__).resolve().parent
inputs = base/'inputs'
prev_recur = Path('/var/tmp/alexdoran_pvhold_20261125')
seed = '97526000'
gpu = '1'
core = '8'
pvs = {n:(d,one) for n,d,one in (l.split() for l in (inputs/'roster_doses.txt').read_text().splitlines())}
release = json.loads((inputs/'REL_ROSTER_20261125.json').read_text())['primary_pick']['picked']
recurrent = {r[0]:r[1:] for r in (l.split() for l in (prev_recur/'roster_ph.txt').read_text().splitlines())}
recur_nets = sorted(f.stem.removeprefix('ph_') for f in (prev_recur/'specs').glob('ph_s*.txt'))
assert set(pvs)==set(release) and len(pvs)==18 and len(recur_nets)==16
env0 = dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',DBS_THREADS='1')
pilot = sys.argv[1]=='pilot'
if sys.argv[1] not in ('pilot','roster'): raise ValueError(sys.argv)
def run(tag,cmd,env,out):
    exitpath=out/'exit_code.txt'
    if exitpath.exists() and exitpath.read_text().strip()=='0': return
    using=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    if using: raise RuntimeError(('assigned GPU occupied',using))
    with (base/'logs'/f'{tag}.launch').open('x') as log:
        print(tag, time(),flush=True)
        json.dump(dict(cmd=list(map(str,cmd)),env={k:v for k,v in env.items() if k not in os.environ or os.environ[k]!=v}),log,default=str); log.write('\n');log.flush()
        proc=subprocess.run(list(map(str,cmd)),env=env,stdout=log,stderr=subprocess.STDOUT)
    if proc.returncode or exitpath.read_text().strip()!='0': raise RuntimeError((tag,proc.returncode))
def rec(n,is_pilot):
    spec=('pk_' if is_pilot else 'ph_')+n+'.txt'
    route='off:rec:PV;md1const:rec:PV;offself:play:off:0:820:same:PV;md1self:play:md1const:0:820:same:PV;hold:play:off:0:820:same:PV' if is_pilot else 'off:rec:PV;hold:play:off:0:820:same:PV'
    ck,_,pvsev,digest=recurrent[n]
    assert sha256(Path(ck).read_bytes()).hexdigest()==digest
    cmd=['bash',prev_recur/'sepctl_cell.sh',n,'seq2rec',seed,'4',ck,pvsev,gpu,core,base,base/'redir',prev_recur/'specs'/spec]
    run('rec_'+n,cmd,dict(env0,MW_SRC_IN=str(Path.home()/'b12_b15_20261123/b13route_source'),MW_ROUTE_IN=route),base/('out_seq2rec_'+n))
def pv(n,mode,state,is_pilot):
    dose,one=pvs[n]; rel=release[n]; rung=rel[1:].replace('p','.') if rel!='W' else ''
    tag=f'{mode}_{n}_{state}'; out=base/tag
    env=dict(env0,NET=n,STATE=state,GPU=gpu,CORE=core,OUT=str(out),LOG=str(base/'logs'/(tag+'.log')),
             DOSES=dose,PLAN=str(inputs/'roster18.json'),SEED0=seed,WIN0='420',WIN1='430',MDCOND_UNBLIND='1')
    if mode=='release':
        env.update(RELDOSES=' '.join(dict.fromkeys(([rung] if rung else [])+(['0.25'] if is_pilot else []))),RELMATCHMEAN=one)
        if is_pilot: env['DOSES']=' '.join(dict.fromkeys([dose,format(float(one)/2,'.6g')]))
        launcher='mdrel_launch.sh'
    else:
        launcher='mdgain_launch.sh'
        if mode=='held' and dose!='0':env['HOLDDOSE']=dose
        elif mode=='selfoff':env.update(DOSES='0',HOLDDOSE='0',HOLDLABEL='SW',HOLDDONOR='W')
        elif mode=='selfon':env.update(HOLDDOSE=dose,HOLDLABEL='ST',HOLDDONOR='G'+dose.replace('.','p'))
    run(tag,['bash',inputs/launcher],env,out)
if pilot:
    for n in ('s1001','s1010'):rec(n,True)
    for n in ('s1001','s1004'):
        for mode,state in [('release','pv_output_hypo'),('held','pv_output_hypo'),('release','healthy'),('selfoff','pv_output_hypo'),('selfon','pv_output_hypo')]:pv(n,mode,state,True)
else:
    assert (base/'gate_pass.json').exists()
    for n in recur_nets:
        if n not in ('s1001','s1010'):rec(n,False)
    for n in sorted(pvs):
        if n not in ('s1001','s1004'):
            for mode,state in [('held','pv_output_hypo'),('release','pv_output_hypo'),('release','healthy')]:pv(n,mode,state,False)
print('DONE',sys.argv[1],flush=True)
