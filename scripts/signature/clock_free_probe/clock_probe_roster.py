import json, os, subprocess, sys, time
from hashlib import sha256
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
roster = json.loads((root / 'C86_D2_ROSTER_20261126.json').read_text())
wave = Path('/var/tmp/alexdoran_fig4sess_20261115/tables/ol_w_gain_k100.npz')
checks = ('md1', 'md2', 'exc', 'inh', 'field_pfc_mazzoni', 'field_md_current', 'md_counts')
B, K = 4, 42
dose = .0459134615957737 / 2
naming = {'G': 'gain_half', 'P': 'pv_output_hypo', 'E': 'pyr_synaptic_gain_loss'}
def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def run(net, state, phase='roster'):
    cfg = roster[net]
    short = phase == 'zero'
    k = 6 if short else K
    gpu = int(os.environ.get('C86_EVAL_GPU', '2'))
    tag = f'C86D2b_{phase}_{net}_{state}'
    target = root / tag
    target.mkdir(exist_ok=True)
    idx = list(roster).index(net)
    seq = 471360 + idx
    gap_seed = 971860 + idx
    gaps = np.random.RandomState(gap_seed).randint(1, 6, size=k)
    length = int(820 * k + 10 * gaps.sum())
    elapsed = np.arange(length)
    on = (elapsed >= 175) & (((elapsed - 175) // 1600) % 2 == 1)
    pulse_samples = np.rint(np.arange(int(np.ceil(length * .26))) / .26).astype(int)
    pulse_samples = pulse_samples[pulse_samples < length]
    pulse_samples = pulse_samples[on[pulse_samples]]
    levels = np.zeros((length, B), dtype='float32')
    if not short:
        levels[pulse_samples, :] = dose
    schedule = target / 'schedule.npz'
    if schedule.exists():
        with np.load(schedule, allow_pickle=False) as archived:
            assert np.array_equal(archived['level'], levels) and archived['g_on'].item() == 0
    else:
        np.savez_compressed(schedule, level=levels, g_on=0)
    ck = Path(cfg['ck_workpc'])
    assert digest(ck) == cfg['sha_dl']
    if state == 'H':
        cond = 'healthy'
    else:
        cond = f'{naming[state]}@{cfg[state]}'
        assert cfg[state] != '-'
    arms = ('nodevice,withhold,replay_exact' if short else
            'withhold,replay_exact' if phase == 'pilot' else 'replay_exact')
    args = [sys.executable, str(root / 'dbs_eval_mechwire.py'), '--mode','resetfree',
            '--name',tag,'--ckpt',str(ck),'--checks','0','--B',str(B),'--K',str(k),'--chain_conds','conflict',
            '--pcoh_conflict','0.65','--rf_conds',cond,'--rf_join','1','--rf2_carry','all','--rf2_cc_segs','0',
            '--rf_gap_min','1','--rf_gap_max','5','--seq_seed',str(seq),'--rf_gap_seed',str(gap_seed),
            '--rf_dev_on_trial','0','--rf_arms',arms,'--rf_tonic_mask','all','--rf5_rec','0',
            '--rf_wave',str(wave),'--rf_wave_rows','0,819','--rf_replay_file',str(schedule),
            '--rf_replay_file_sha',digest(schedule),'--rf_outd',str(target)]
    env = dict(os.environ, MW_RF_REPLAY_VOLTAGE='1', EVAL_GPU=str(gpu), DBS_THREADS='1',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    input_files = [ck, wave, root/'mechwire_core.py', root/'dbs_eval_mechwire.py',
                   root/'C86_D2_ROSTER_20261126.json', schedule,
                   Path.home()/'remote-work/ZFINAL_20261001/pfc-md/multi_4present_context/norse_lif_rnn.py']
    command = dict(args=args, voltage_replay=True, gpu=gpu, inputs={str(p):digest(p) for p in input_files})
    if (target/'exit.json').exists():
        assert json.loads((target/'command.json').read_text()) == command
        done = json.loads((target/'exit.json').read_text())
        rc, elapsed_s = done['exit'], done['seconds']
    else:
        (target/'command.json').write_text(json.dumps(command,indent=2))
        start = time.time()
        with (target/'run.log').open('x') as log:
            rc = subprocess.run(args, env=env, cwd=root, stdout=log, stderr=subprocess.STDOUT).returncode
        elapsed_s = time.time()-start
        (target/'exit.json').write_text(json.dumps(dict(exit=rc, seconds=elapsed_s)))
    log = (target/'run.log').read_text()
    assert rc == 0 and 'DONE ALL_HARD_PASS True' in log, target
    assert 'direct MD-only voltage replay' in log, target
    npz = next(target.glob(f'RF_{tag}_*.npz'))
    with np.load(npz, allow_pickle=False) as z:
        assert np.array_equal(z['replay_exact|gate'], levels != 0)
        for f in checks:
            assert np.isfinite(z['replay_exact|'+f]).all()
        if phase in ('pilot','zero'):
            cutoff = length if short else int(pulse_samples[0])
            for field in checks[:-1]:
                assert np.array_equal(z['replay_exact|'+field][:cutoff],z['withhold|'+field][:cutoff]), (target,field)
            for field in ('lab','tg'):
                assert np.array_equal(z['replay_exact|'+field],z['withhold|'+field]), (target,field)
            assert np.array_equal(z['replay_exact|md_counts'][:cutoff//10],z['withhold|md_counts'][:cutoff//10])
        if phase == 'zero':
            assert np.array_equal(z['replay_exact|pred'],z['nodevice|pred'])
        diff = None
        if phase == 'pilot':
            if not (.25 < len(pulse_samples) / np.count_nonzero(on) < .27 and np.mean(on) > .45):
                raise ValueError('insufficient clock-driven samples')
            on_frame = on.reshape(-1,10).all(1)
            assert int(on_frame.sum()) > 1200
            md = [float(np.mean(z[a+'|md_counts'][on_frame]) / (256*.02)) for a in ('withhold','replay_exact')]
            diff = md[1] - md[0]
            assert diff > 0, (target,md)
            assert np.unique(np.searchsorted(z['trial_g_hidden'],pulse_samples)).size > 30
    print(json.dumps(dict(status='cell_pass', net=net, state=state, phase=phase, seconds=elapsed_s,
                          paired_md_hz_diff=diff, path=str(npz), sha256=digest(npz))), flush=True)

if sys.argv[1:] == ['pilot']:
    run('s1001','G','zero')
    run('s1001','G','pilot')
    run('s1003','E','pilot')
    print(json.dumps(dict(status='pilots_passed')),flush=True)
else:
    if len(sys.argv) not in (2,4) or sys.argv[1] != 'roster':
        raise SystemExit('usage: clock_probe_roster.py pilot | roster [shard_index shard_count]')
    shard, shard_count = map(int, sys.argv[2:]) if len(sys.argv) == 4 else (0,1)
    if not 0 <= shard < shard_count:
        raise ValueError('invalid shard')
    cells = [(net,state) for net,cfg in roster.items() for state in ('H','G','P','E')
             if not (state == 'G' and cfg[state] == '-') and
             (net,state) not in [('s1001','G'),('s1003','E')]]
    selected = cells[shard::shard_count]
    print(json.dumps(dict(status='roster_start', shard=shard, shards=shard_count,
                          cells=selected)),flush=True)
    for net,state in selected:
        run(net,state)
    print(json.dumps(dict(status='roster_complete', shard=shard, shards=shard_count,
                          cells=len(selected))),flush=True)
