"""D4 uses the frozen C42 doses, C74 trials, C55 cortical gain replay and original paired scorer."""
from contextlib import ExitStack
from pathlib import Path
import fcntl, hashlib, json, os, subprocess, sys, time
import numpy as np
base=Path(__file__).resolve().parent
parent=base.parent
sys.path.insert(0,str(parent))
import score_seq2 as owner
roster=sorted(owner.pvs)
pilot=['s1001','s1004']
protocol=parent/'inputs/roster18.json'
plan=json.loads(protocol.read_text())['A8_PAIRED_HARM_20261124']['roster']
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(name,data):
    with (base/name).open('x') as fh:json.dump(data,fh,indent=2,allow_nan=False)
def settings(net):
    lab=owner.release[net]
    return {'dose':0.0 if lab=='W' else float(lab[1:].replace('p','.')), 'match_mean':owner.pvs[net][1],
            'checkpoint':plan[net]['checkpoint'],'checkpoint_sha256':plan[net]['checkpoint_sha256'],
            'pv_severity':plan[net]['states']['pv_output_hypo']['severity'],'archive_arm':lab}
def capture(group):
    unlock=json.loads((base/'D4_GPU_RELEASE.json').read_text())
    card=str(unlock['workpc_gpu']); assert card in ['0','1','3']
    if card=='3':
        assert unlock.get('released_by_root_after_WCST') and unlock.get('coordinator_notified'), 'root release and coordinator notification required'
        assert Path('/var/tmp/alexdoran_wcst_20261124/score_screen_E25/DONE').is_file() and not Path('/proc/446769').exists(), 'WCST series still owns GPU3'
    else:assert unlock.get('released_by_root_after_C74'), 'root release after C74 required'
    core={'0':'6','1':'8','3':'7'}[card]
    active=subprocess.check_output(['nvidia-smi','-i',card,'--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    if active:raise RuntimeError(('card occupied',card,active))
    for q in Path('/proc').glob('[0-9]*'):
        try:
            aff=os.sched_getaffinity(int(q.name));cmd=(q/'cmdline').read_bytes().split(b'\0')[0]
            if b'python' in cmd and len(aff)==1 and ((int(core) in aff) or (int(core)+10 in aff)):raise RuntimeError(('physical core occupied',core,q.name))
        except (PermissionError,FileNotFoundError,ProcessLookupError):pass
    locked=base/'D4_ASSIGNED_DEVICE.json'
    if not locked.is_file():write(locked.name,{'workpc_gpu':card,'cpu':core})
    assert json.loads(locked.read_text())=={'workpc_gpu':card,'cpu':core}, 'D4 must remain on its one assigned card'
    if group=='roster':assert (base/'D4_GATE.json').is_file()
    pins=json.loads((base/'D4_PINS.json').read_text())
    amendment=json.loads((base/'D4_RESOURCE_AMENDMENT.json').read_text())
    assert digest(base/'D4_PINS.json')==amendment['original_pins_sha256']
    for path,expected in pins['code_or_input_sha256'].items():
        if Path(path)==Path(__file__).resolve():
            assert expected==amendment['original_driver_sha256'];expected=amendment['amended_driver_sha256']
        assert digest(Path(path))==expected,path
    for net in (pilot if group=='pilot' else [n for n in roster if n not in pilot]):
        cell=base/net;st=settings(net)
        assert st==pins['roster'][net] and digest(Path(st['checkpoint']))==st['checkpoint_sha256']
        if (cell/'exit_code.txt').is_file() and (cell/'exit_code.txt').read_text().strip()=='0':continue
        busy=subprocess.check_output(['nvidia-smi','-i',card,'--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
        if busy:raise RuntimeError(('card occupied',card,busy))
        env=dict(os.environ,NET=net,STATE='pv_output_hypo',GPU=card,CORE=core,
                 OUT=str(cell),LOG=str(base/(net+'.log')),DOSES='0',D4_MULT=str(st['dose']),D4_PILOT=str(int(net in pilot)),
                 RELMATCHMEAN=st['match_mean'],PLAN=str(protocol),SEED0='97526000',WIN0='420',WIN1='430',
                 DBS_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        with (base/(net+'.launch')).open('x') as log:
            print(net,flush=True);subprocess.run(['bash',base/'mdrel_hold_launch.sh'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        assert (cell/'exit_code.txt').read_text().strip()=='0'
    print('DONE',group)
def cell_data(n,gate=False):
    folder=base/n; archive=parent/f'release_{n}_pv_output_hypo';owner.sidecar(folder,n);owner.sidecar(archive,n)
    with ExitStack() as stack:
        get=lambda d,l:stack.enter_context(owner.arm(d,n,l))
        f,u,b=[get(folder,l) for l in ['W','U','B']];af=get(archive,'W');au=get(archive,owner.release[n])
        parity=[owner.identity(f,af),owner.identity(u,au)]
        assert min(parity)>=20
        hz=[owner.health(z) for z in [f,u,b]]
        for z in [u,b]:owner.equals(f,z,owner.pairkeys)
        meta=json.loads(str(f['meta']));assert meta['fault']=='pv_output_hypo' and np.isclose(meta['sev'],settings(n)['pv_severity'])
        nr=sum(meta['ncell'][:4]);nm=sum(meta['ncell'][4:]);nsteps=256*820
        owner.equals(b,f,['gp_Emean','gp_Espread','g','gcell','d4_donor_sha256'])
        assert np.array_equal(b['d4_k_check'],[nsteps*nr,0]) and np.array_equal(b['gainpat'],[0,3280,4,0])
        owner.equals(u,b,['d4_command','d4_delivery']);assert u['d4_command'].shape==(256,820)
        assert u['d4_delivery'][0]==3280 and u['d4_delivery'][1]==nm and u['d4_delivery'][3]==0
        for z in [u,b]:assert np.isfinite(z['d4_realised_current']).all()
        result={'C42_dose':settings(n)['dose'],'archived_W_U_matching_arrays':parity,'md_hz_F_U_B':hz,
                'complete_cellwise_K_count_and_max_abs_error':b['d4_k_check'].tolist(),
                'command_sha256':hashlib.sha256(u['d4_command'].tobytes()).hexdigest(),
                'command_mean_and_reversal':[float(u['d4_command'].mean()),float(u['d4_delivery'][2])],
                'applied_current_mean_U_B':[float(z['d4_realised_current'].mean()) for z in [u,b]],
                'applied_current_abs_mean_U_B':[float(np.abs(z['d4_realised_current']).mean()) for z in [u,b]]}
        if gate:
            s0,su,zero,low=[get(folder,l) for l in ['Fself','Uself','R0','Low']]
            result['off_self_on_self_zero_matching_arrays']=[owner.identity(x,y) for x,y in [(f,s0),(u,su),(f,zero)]]
            for z in (s0,su):assert np.array_equal(z['d4_k_check'],[nsteps*nr,0])
            assert np.all(zero['d4_realised_current']==0) and np.all(zero['d4_command']==0)
            result['md_hz_low']=owner.health(low);assert result['md_hz_low']<hz[0]
        else:
            vals=[owner.values(z,owner.held) for z in [f,u,b]]
            result.update(arms={l:owner.kv(v) for l,v in zip(('F','U','B'),vals)},contrasts=owner.holds(*vals))
        return result
def pins():
    archive=Path.home()/'b12_b15_20261123'
    files=[Path(__file__),base/'cpu_gate.py',base/'mdrel_hold_launch.sh',base/'src/SHA256SUMS.txt',base/'src/model_override/norse_lif_rnn.py',
           base/'src/dbs_eval_mechwire.py',base/'src/mechwire_core.py',parent/'score_seq2.py',protocol]
    files+=list((parent/'inputs').glob('*.txt'))+list((parent/'inputs').glob('*.py'))+[parent/'inputs/REL_ROSTER_20261125.json',parent/'inputs/mdrel_launch.sh']
    files += [archive/t/f for t in ['mdgain_source_20261125','mdrel_source_20261125'] for f in ['mechwire_core.py','model_override/norse_lif_rnn.py','dbs_eval_mechwire.py']]
    write('D4_PINS.json',dict(roster={n:settings(n) for n in roster},code_or_input_sha256={str(p):digest(p) for p in files},
          sequence=list(range(97526000,97526004)),paired_trial_mask_zero_based_half_open=[128,256],primary='paired network median (U-B) sensitivity dprime',
          secondary='U-F, B-F, (U-B)-0.5*(U-F); balanced accuracy and both instructions; paired median network bootstrap 10000 rng0',
          actuator='130 Hz across trials, P=0.5 U=0.35 recovery 100 ms decay 10 ms; conductance cap 1.5, original network-matched dose entire sequence',
          zero_network='s1018: explicitly render U and B with zero finite-release dose',pilots=pilot,trial_batches='4 x 64; all 820 substeps and all 1024 cortical cells; MD 256 cells'))
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='pins':pins()
    elif mode in ('pilot','roster'):
        with (base/'D4_CAPTURE.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            capture(mode)
    elif mode=='gate':write('D4_GATE.json',dict(technical={n:cell_data(n,True) for n in pilot},raw_sha256={str(k):v for k,v in owner.rawhash.items()}))
    elif mode=='score':
        assert (base/'D4_GATE.json').is_file()
        outstanding=None
        while True:
            missing=[n for n in roster if not (parent/f'release_{n}_pv_output_hypo/exit_code.txt').is_file()]
            if not missing:break
            if missing!=outstanding:print('Waiting for original C74 release controls:',','.join(missing),flush=True)
            outstanding=missing;time.sleep(60)
        tab={n:cell_data(n) for n in roster};summary={k:owner.report([v['contrasts'][k] for v in tab.values()]) for k in ['U-F','U-B','B-F','half_excess']}
        write('D4_SCORE.json',dict(primary=summary,networks=tab,raw_sha256={str(k):v for k,v in owner.rawhash.items()}))
    else:raise ValueError(mode)
