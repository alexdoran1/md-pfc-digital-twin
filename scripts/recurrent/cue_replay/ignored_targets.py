from pathlib import Path
import numpy as np,json,re,hashlib,importlib.util
root=Path('/var/tmp/alexdoran_ee_cue_replay_20261128')
archive=Path('/var/tmp/alexdoran_routescan_seq2_20261116')
taskpath=Path.home()/'remote-work/ZFINAL_20261001/pfc-md/multi_4present_context/task.py'
digest=lambda b:hashlib.sha256(b).hexdigest()
sm=importlib.util.spec_from_file_location('task',taskpath); module=importlib.util.module_from_spec(sm); sm.loader.exec_module(module)
out={}
for lane in sorted(archive.glob('s*_EE/DONE')):
 a=lane.parent; net=a.name[:-3]; log=(a/'run.log').read_text(); hpfile=Path(re.findall(r'(/[^\s]+/hp\.json) \(eval:rule_switch_audit',log)[0]); hp=json.loads(hpfile.read_text())['hp']
 args=json.loads(next(l.split('[DBS] args ',1)[1] for l in log.splitlines() if l.startswith('[DBS] args ')))
 hp.update(cue_uncertainty=1.0,p_coh_mix=None,sparsity_mix=None,sparsity_HL=0.0,reversal=False,p_coh=float(args['pcoh_conflict']))
 assert hp['cue_timing']=='early' and not hp.get('ambiguous_stim',False)
 allrows={k:[] for k in ('cue','ctxhl','instructed_modality','tc','lab','nominal','actual','ties')}; xhash=[]
 for s in range(96020000,96020004):
  hp['rng']=np.random.RandomState(s); np.random.seed(s); t=module.generate_trials('HL_task',hp,'random',batch_size=64,noise_on=False)
  cue=np.asarray(t.strength_cue); ctxhl=np.broadcast_to(t.context_HL,cue.shape); inst=(cue*ctxhl<=t.strength_0).astype(int); tc=np.asarray(t.target_choice)
  t0,t1=t.epochs['stimulus']; assert np.all(t0==72) and np.all(t1==77)
  x=np.asarray(t.x); xhash.append(digest(x.tobytes())); v=x[72:77,:,-6:-2].mean(axis=0)
  vis=(v[:,0]<=v[:,1]).astype(int); aud=2+(np.abs(v[:,2])<=np.abs(v[:,3])).astype(int)
  actual=np.where(inst==0,aud,vis); ties=np.where(inst==0,np.abs(v[:,2])==np.abs(v[:,3]),v[:,0]==v[:,1])
  for k,values in [('cue',cue),('ctxhl',ctxhl),('instructed_modality',inst),('tc',tc),('lab',tc-1),('nominal',t.wrong_ctx_choice-1),('actual',actual),('ties',ties)]: allrows[k].extend(values.tolist())
 with np.load(a/f'MW_{net}_EE_untreated.npz') as z:
  for key in ['cue','ctxhl','instructed_modality','tc','lab']: assert np.array_equal(allrows[key],z[key]), (net,key)
  assert np.all(np.asarray(allrows['nominal'])//2!=z['lab']//2) and np.all(np.asarray(allrows['actual'])//2!=z['lab']//2)
 out[net]={k:allrows[k] for k in ('nominal','actual','ties')};out[net].update(task_sha=digest(taskpath.read_bytes()),hp_sha=digest(hpfile.read_bytes()),hp_path=str(hpfile),xhash=xhash)
(root/'ignored_inputs.json').write_text(json.dumps(out)); print(len(out), len({tuple(v['xhash']) for v in out.values()}),'sets of raw stimuli; sample sensory disagreements/ties', [(k,sum(t!=u for t,u in zip(v['nominal'],v['actual'])),sum(v['ties'])) for k,v in list(out.items())[:2]])

