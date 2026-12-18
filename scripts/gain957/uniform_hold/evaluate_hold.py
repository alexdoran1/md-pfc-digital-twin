from pathlib import Path
import hashlib,json,os,subprocess,sys,time
base=Path(__file__).resolve().parent
src=Path.home()/'b12_b15_20261123/mdgain_source_20261125'
archive=Path('/tmp/f3rep_20261122/O')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run_net(net,gpu,pilot):
 rows=[x.split() for x in (archive/'sweep_roster.txt').read_text().splitlines()]
 _,ck,sev,_,_=next(x for x in rows if x[0]==net)
 assert sev!='-' and gpu in ('0','1')
 stage='pilot' if pilot else 'roster';d=base/f'hold_{stage}_{net}';d.mkdir(exist_ok=False)
 cue=archive/'tables/fp_sw_w_gain_p130_a100.npz'
 arms={'F':'NONE','U':str(cue),'B':str(cue)}
 gp=['F:rec','B:K:F']
 if pilot:
  arms.update(SF='NONE',SU=str(cue));gp.extend(['U:rec','SF:K:F','SU:K:U'])
 extra=';'.join(f'{a}:{p}:gain_half:{sev}:{net}' for a,p in arms.items())
 env=dict(os.environ,EVAL_GPU=gpu,MW_OUTD=str(d),MDCOND_WRITE=str(d),MW_GROUPS='pvx',MW_NOWRITE='1',MW_NB='4',MW_SEED0='95700000',MW_W0='420',MW_W1='720',MW_EXTRA_U=extra,MW_GAINPAT=';'.join(gp),MW_STIM_UNFILTERED='1',MW_EEOP='0',PYTHONDONTWRITEBYTECODE='1',DBS_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
 args=['nice','-n','10','taskset','-c',gpu,sys.executable,str(Path(__file__).resolve()),'audit','--mode','mechwire','--ckpt',ck,'--name',f'paper1_gainhold_{net}_{stage}','--ceilchk_run','F2R4_pv_output_hypo_'+net,'--fault','pv_output_hypo','--sev','0.3','--B','64','--pcoh_conflict','0.65','--checks','1','--sanity','0','--npz_lite','1','--save_current_fields','1']
 hashes={str(p):sha(p) for p in [Path(__file__).resolve(),Path(ck),cue,archive/'sweep_roster.txt',src/'dbs_eval_mechwire.py',src/'mechwire_core.py',src/'model_override/norse_lif_rnn.py']}
 (d/'command.json').write_text(json.dumps(dict(command=args,env={k:v for k,v in env.items() if k.startswith(('MW_','MDCOND','EVAL_GPU','DBS_THREADS','OMP','OPENBLAS','MKL'))},inputs=hashes),indent=2))
 start=time.monotonic()
 with (d/'run.log').open('x') as log:result=subprocess.run(args,cwd=src,env=env,stdout=log,stderr=subprocess.STDOUT)
 (d/'exit.json').write_text(json.dumps(dict(exit=result.returncode,seconds=time.monotonic()-start)))
 sys.exit(result.returncode)
def run_absolute(net, gpu, pilot):
 # Reuse the published C59 amplitude table, clock, inputs, seed and ordinary outputs.
 clock = Path('/var/tmp/alexdoran_paper1_finish_20261126')
 if gpu not in ('0', '1'): raise ValueError('C78 requires C59 RTX 4090 hardware')
 rows = [x.split() for x in (archive/'sweep_roster.txt').read_text().splitlines()]
 _, ck, sev, _, _ = next(x for x in rows if x[0] == net)
 if sev == '-': raise ValueError('C78 gain lesion not admitted')
 stage = 'pilot' if pilot else 'roster'
 name = f'c78_abshold_{stage}_{net}'
 d = base/name
 d.mkdir(exist_ok=False)
 table = archive/'tables/fp_sw_w_const_p130_a100.npz'
 strengths = {'q50': .5, 'q100': 1, 'hold_q50': .5, 'hold_q100': 1}
 arms = {'off': 'NONE', **{a: str(table) for a in strengths}}
 gp = ['off:rec', 'hold_q50:K:off', 'hold_q100:K:off']
 if pilot:
  arms['zero'] = str(table); strengths['zero'] = 0
  donors = ('off', 'q50') if net == 's1001' else ('q100',)
  for donor in donors:
   arm = f'self_{donor}'; arms[arm] = arms[donor]
   if donor != 'off':
    strengths[arm] = strengths[donor]; gp.insert(1, f'{donor}:rec')
   gp.append(f'{arm}:K:{donor}')
 env = dict(os.environ, MW_OUTD=str(d), MW_GROUPS='pvx', MW_NOWRITE='1', MW_NB='4',
            MW_SEED0='95700000', MW_W0='420', MW_W1='720', MW_MD_EPOCH_COUNTS='1',
            MW_STIM_UNFILTERED='1', MW_ABS130=';'.join(f'{a}:{s}' for a,s in strengths.items()),
            MW_EXTRA_U=';'.join(f'{a}:{p}:gain_half:{sev}:{net}' for a,p in arms.items()),
            MW_GAINPAT=';'.join(gp), EVAL_GPU=gpu, DBS_THREADS='1', OMP_NUM_THREADS='1',
            OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
 study_source = base/'c78_source'
 dbs = Path.home()/'remote-work/ZFINAL_20261001/scratchpad/opt/dbs'
 prov = d/'prov'; prov.mkdir()
 for link, target in ((dbs/f'dbs_{name}.json', d/'evaluator.json'),
                      (dbs/f'dbs_{name}.npz', d/'evaluator.npz'),
                      (dbs/'prov'/f'DBS_{name}', prov)):
  link.symlink_to(target, target_is_directory=target == prov)
 args = ['nice', '-n', '10', 'taskset', '-c', gpu, sys.executable, str(Path(__file__).resolve()),
         'audit_absolute', '--mode', 'mechwire', '--ckpt', ck, '--name', name,
         '--ceilchk_run', f'F2R4_pv_output_hypo_{net}', '--fault', 'pv_output_hypo', '--sev', '0.3',
         '--B', '64', '--checks', '1', '--sanity', '0', '--npz_lite', '1', '--save_current_fields', '1']
 inputs = {str(p): sha(p) for p in (Path(ck), table, archive/'sweep_roster.txt',
           study_source/'dbs_eval_mechwire.py', study_source/'mechwire_core.py',
           clock/'evaluate_hold.py', Path(__file__).resolve())}
 (d/'command.json').write_text(json.dumps(dict(args=args, env={k:v for k,v in env.items()
     if k.startswith(('MW_', 'EVAL_GPU', 'DBS_THREADS', 'OMP', 'OPENBLAS', 'MKL'))}, inputs=inputs), indent=2))
 start = time.monotonic()
 with (d/'run.log').open('x') as log:
  result = subprocess.run(args, cwd=study_source, env=env, stdout=log, stderr=subprocess.STDOUT)
 (d/'exit.json').write_text(json.dumps(dict(exit=result.returncode, seconds=time.monotonic()-start)))
 sys.exit(result.returncode)

def audit(audit_source=src):
 # Measure the vector returned by the existing GainPat, leaving the implementation and outputs untouched.
 import runpy,numpy as np
 sys.path.insert(0,str(audit_source))
 import mechwire_core as owner
 original_begin,original_call,original_end=owner.GainPat.begin,owner.GainPat.__call__,owner.GainPat.end
 def begin(self,label):
  original_begin(self,label)
  self.vector_error=self.torch.zeros(2,device=self.devc);self.vector_count=0
 def call(self,g):
  out=original_call(self,g)
  if self.cur['mode']=='K':
   nr=self.n_rnn;donor=self.ref[self.k-1].to(out.dtype)
   self.vector_error[0]=self.torch.maximum(self.vector_error[0],(out[:,:nr]-donor).abs().max())
   if out.shape[1]>nr:
    self.vector_error[1]=self.torch.maximum(self.vector_error[1],(out[:,nr:]-g[:,nr:]).abs().max())
   self.vector_count+=out.shape[0]
  return out
 def end(self,D):
  if self.cur and self.cur['mode']=='K':
   D['K_vector_max_abs_error']=self.vector_error.detach().cpu().numpy()
   D['K_trial_steps_checked']=np.array(self.vector_count,dtype=np.int64)
  original_end(self,D)
 owner.GainPat.begin,owner.GainPat.__call__,owner.GainPat.end=begin,call,end
 sys.argv=[str(audit_source/'dbs_eval_mechwire.py')]+sys.argv[2:]
 runpy.run_path(sys.argv[0],run_name='__main__')
if __name__=='__main__':
 if sys.argv[1]=='audit':audit()
 elif sys.argv[1]=='audit_absolute':audit(base/'c78_source')
 elif sys.argv[4:]==['--waveform','absolute130']:run_absolute(sys.argv[1],sys.argv[2],sys.argv[3]=='pilot')
 else:run_net(sys.argv[1],sys.argv[2],sys.argv[3]=='pilot')
