from pathlib import Path
import datetime, hashlib, json, os, socket, subprocess, sys, time
import numpy as np
OUT = Path('/var/tmp/alexdoran_ee_cue_replay_20261128')
ARCH = Path('/var/tmp/alexdoran_routescan_seq2_20261116')
SRC = Path.home()/'remote-work/ZFINAL_20261001/scratchpad/opt/dbs_mechwire_F2R4/study_r300_20261027/source_md2vip_20261114'
KEYS = ['cue','ctxhl','instructed_modality','pred','lab','tc']
SHA = {'dbs_eval_mechwire.py':'75c3da72888d0fb00208e0f42b6cb6a6ed0814b9d454bee42b310ff4f989380c','mechwire_core.py':'13db2473134fc31f2454a5ba0b01f43bcae4814d3810585713db36c6cef8139e'}
HOST = socket.gethostname().split('.')[0]
ROSTER = {'Sage1':'s1001 s1002 s1011 s1017 s1018 s1019 s1020 s1021 s1022 s1023 s21 s404 s456 s7'.split(),'dl':'s1003 s1010 s1012 s1013 s1014 s1015 s1016'.split()}
def pin(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def main(gpu, nets):
 for name,digest in SHA.items():
  assert pin(SRC/name)==digest, name
 assert set(nets)<=set(ROSTER[HOST]), (HOST,nets)
 assert set(ROSTER[HOST])=={p.parent.name.removesuffix('_EE') for p in ARCH.glob('s*_EE/DONE')}
 for net in nets:
  a=ARCH/(net+'_EE')
  h=(a/'hashes.txt').read_text().splitlines()
  ckhash, ckpath = h[1].split(); assert pin(Path(ckpath))==ckhash
  args=json.loads(next(l.split('[DBS] args ',1)[1] for l in (a/'run.log').read_text().splitlines() if l.startswith('[DBS] args ')))
  assert args['ckpt']==ckpath and args['B']==64 and args['checks']==1 and '96020000' in h[0]
  with np.load(a/('MW_'+net+'_EE_untreated.npz')) as old:
   meta=json.loads(str(old['meta'])); severity=meta['sev']; assert meta['fault']=='pyr_synaptic_gain_loss' and meta['stim']=='none'
  u=';'.join(label+':NONE:pyr_synaptic_gain_loss:'+str(severity)+':'+net for label in ('EE_off','EE_full','EE_cue'))
  route='healthy:rec:EE;EE_full:play:healthy:0:820:same:EE;EE_cue:play:healthy:20:420:same:EE'
  cell=OUT/net
  if (cell/'PASS.json').exists(): continue
  cell.mkdir(exist_ok=True)
  expected={'MW_'+net+'_'+k+'.npz' for k in ('healthy','EE_off','EE_full','EE_cue')}
  existing={f.name for f in cell.glob('MW*')}
  if existing:
   assert existing==expected and (cell/'pins.json').exists(), ('incomplete saved arrays',cell)
   prev=json.loads((cell/'pins.json').read_text())
   assert prev['checkpoint_hash']==ckhash and prev['route']==route and prev['seed']==96020000 and prev['source']==SHA
   t=float(prev['started'])
  else:
   uuid=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
   assert uuid not in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True)
   command=[sys.executable,str(SRC/'dbs_eval_mechwire.py'),'--mode','mechwire','--ckpt',ckpath,'--name','cuecontrol_'+net,'--ceilchk_run',args['ceilchk_run'],'--fault',args['fault'],'--sev',str(args['sev']),'--B','64','--checks','1','--sanity','0','--npz_lite','1','--save_current_fields','1']
   env=dict(os.environ,EVAL_GPU=str(gpu),MW_OUTD=str(cell),MW_GROUPS='healthy',MW_NB='4',MW_NOWRITE='1',MW_SEED0='96020000',MW_W0='20',MW_W1='420',MW_EXTRA_U=u,MW_ROUTE=route,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
   t=time.time(); print(net,'start',t,'gpu',gpu,flush=True)
   (cell/'pins.json').write_text(json.dumps(dict(net=net,host=HOST,gpu=gpu,command=command,seed=96020000,source=SHA,checkpoint_hash=ckhash,arch=str(a),route=route,U=u,roster=ROSTER,started=t),indent=2))
   with (cell/'run.log').open('w') as log: subprocess.run(command,cwd=SRC,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,check=True)
  def load(path):
   with np.load(path) as z:
    return {k:z[k] for k in KEYS+['meta']+(['route'] if 'route' in z.files else [])}
  def record(folder,label): return load(folder/('MW_'+net+'_'+label+'.npz'))
  new={k:record(cell,k) for k in ['healthy','EE_off','EE_full','EE_cue']}
  for cur,ref in [('healthy','healthy'),('EE_off','EE_untreated'),('EE_full','EE_UhH_EE')]:
   old=record(a,ref)
   for k in KEYS: assert np.array_equal(new[cur][k],old[k]),(cur,k)
   if cur=='EE_full': assert np.allclose(new[cur]['route'],old['route'],rtol=1.e-6,atol=1.e-8)
  for k in KEYS[:-3]+['lab','tc']: assert np.array_equal(new['EE_cue'][k],new['EE_off'][k]),k
  assert np.array_equal(new['healthy']['pred'],new['EE_full']['pred'])
  assert np.array_equal(new['EE_off']['pred'],record(a,'EE_Uself')['pred'])
  for label,count in [('EE_full',820),('EE_cue',400)]:
   assert new[label]['route'][2]==count*256*819 and new[label]['route'][0]>0,(label,new[label]['route'])
   meta=json.loads(str(new[label]['meta'])); assert meta['q_u']==0 and meta['sev']==severity and meta['stim']=='none'
  elapsed=max(f.stat().st_mtime for f in cell.glob('*.npz'))-t
  (cell/'PASS.json').write_text(json.dumps(dict(host=HOST,net=net,elapsed_sec=elapsed,raw_bytes=sum(f.stat().st_size for f in cell.glob('*.npz')),matched_n=256,route={k:new[k]['route'].tolist() for k in ['EE_cue','EE_full']},completed=time.time()),indent=2))
  print(net,'passed',round(elapsed,1),flush=True)
if __name__=='__main__': main(int(sys.argv[1]),sys.argv[2:])

