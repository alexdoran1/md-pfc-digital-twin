from pathlib import Path
import hashlib,json,os,subprocess,sys,time
base=Path('/var/tmp/alexdoran_paper1_finish_20261126')
ref=Path('/tmp/f3rep_20261122/O'); src=Path.home()/'b12_b15_20261123/b13_source'
net,state,gpu,stage=sys.argv[1:]
gpu=int(gpu)
assert state in ('gain_half','healthy') and stage in ('pilot','roster')
names=(ref/'sweep_roster.txt').read_text().splitlines()
_,ck,gain,_,_=next(s.split() for s in names if s.split()[0]==net); assert gain!='-'
label=f'abs130_{stage}_{net}_{state}';d=base/label;d.mkdir(exist_ok=False)
arms=['off','cue','q25','q50','q100']+(['zero'] if stage=='pilot' else [])
uniform=ref/'tables/fp_sw_w_const_p130_a100.npz'; cue=ref/'tables/fp_sw_w_gain_p130_a100.npz'
table={'off':'NONE','cue':str(cue)}
spec=';'.join(f'{arm}:{table.get(arm,str(uniform))}:{state if state=="gain_half" else ""}:{gain if state=="gain_half" else "0"}:{net}' for arm in arms)
env=dict(os.environ,MW_OUTD=str(d),MW_GROUPS='pvx',MW_NOWRITE='1',MW_NB='4',MW_W0='420',MW_W1='720',MW_SEED0='95700000',MW_MD_EPOCH_COUNTS='1',MW_STIM_UNFILTERED='1',MW_ABS130='q25:0.25;q50:0.5;q100:1;zero:0',MW_EXTRA_U=spec,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',DBS_THREADS='1',EVAL_GPU=str(gpu))
# Direct the evaluator's metadata and provenance to the same volume as trial output.
dbs=Path.home()/'remote-work/ZFINAL_20261001/scratchpad/opt/dbs'
prov=d/'prov';prov.mkdir()
for dst,target in [(dbs/('dbs_'+label+'.json'),d/'evaluator.json'),(dbs/('dbs_'+label+'.npz'),d/'evaluator.npz'),(dbs/'prov'/('DBS_'+label),prov)]:
 dst.symlink_to(target,target_is_directory=target==prov)
args=['nice','-n','10','taskset','-c',str(gpu),sys.executable,str(src/'dbs_eval_mechwire.py'),'--mode','mechwire','--ckpt',ck,'--name',label,'--ceilchk_run','F2R4_pv_output_hypo_'+net,'--fault','pv_output_hypo','--sev','0.3','--B','64','--checks','1','--sanity','0','--npz_lite','1','--save_current_fields','1']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
inputs={str(x):sha(x) for x in (ck,cue,uniform,src/'dbs_eval_mechwire.py',src/'mechwire_core.py',ref/'sweep_roster.txt',Path(__file__))}
(d/'command.json').write_text(json.dumps(dict(args=args,env={k:v for k,v in env.items() if k.startswith(('MW_','OMP','OPENBLAS','MKL','DBS_THREADS','EVAL_GPU'))},inputs=inputs),indent=2))
start=time.time()
with (d/'run.log').open('w') as log:
 result=subprocess.run(args,cwd=src,env=env,stdout=log,stderr=subprocess.STDOUT)
(d/'exit.json').write_text(json.dumps(dict(exit=result.returncode,seconds=time.time()-start)))
sys.exit(result.returncode)
