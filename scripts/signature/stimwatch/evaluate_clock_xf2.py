"""Absolute-clock 130 Hz uniform train in the OTHER faults, for the stimulate-and-watch read.

A copy of Codex's /var/tmp/alexdoran_paper1_finish_20261126/evaluate_clock.py extended by two
things only: the allowed state list now includes pv_output_hypo and pyr_synaptic_gain_loss, whose
qualified severities are read from the C68 cross-fault plan, and the arm list is a flag. Every other
line, every MW_* variable, the seed, the window and the evaluator command are unchanged, so a
gain_half cell run through this script must reproduce the archived abs130 cell bit for bit.
Codex's file is not touched; its sha256 is recorded in command.json as parent_sha256.

v2 (26 Nov 14:05): the gain-severity assertion moved inside the gain branch, so a network with no
qualified gain-loss state (s1011) can still be run in the two new fault states. The gain path is
unchanged, so the identity check of v1 still describes it.

usage: evaluate_clock_xf2.py NET STATE GPU STAGE ARMS
       ARMS is 'full' (off,cue,q25,q100,q50), 'pilot' (off,q25,q50,zero) or 'read' (off,q50)
"""
from pathlib import Path
import hashlib, json, os, subprocess, sys, time
base = Path('/var/tmp/alexdoran_stimwatch_20261126')
parent = Path('/var/tmp/alexdoran_paper1_finish_20261126/evaluate_clock.py')
xplan = Path('/var/tmp/alexdoran_mdrel_20261125/ee_crossfault_20261126/plan.json')
ref = Path('/tmp/f3rep_20261122/O'); src = Path.home() / 'b12_b15_20261123/b13_source'
net, state, gpu, stage, armset = sys.argv[1:]
gpu = int(gpu)
assert state in ('gain_half', 'healthy', 'pv_output_hypo', 'pyr_synaptic_gain_loss')
assert armset in ('full', 'pilot', 'read')
names = (ref / 'sweep_roster.txt').read_text().splitlines()
_, ck, gain, _, _ = next(s.split() for s in names if s.split()[0] == net)
# severity per state: gain from the sweep roster, the two new faults from the C68 plan, healthy zero
if state == 'gain_half':
    assert gain != '-', 'no qualified gain severity for this network'
    fault, sev = 'gain_half', gain
elif state == 'healthy':
    fault, sev = '', '0'
else:
    roster = json.loads(xplan.read_text())['A8_PAIRED_HARM_20261124']['roster']
    fault, sev = state, repr(roster[net]['states'][state]['severity'])
label = f'abs130x_{stage}_{net}_{state}'; d = base / label; d.mkdir(parents=True, exist_ok=False)
arms = {'full': ['off', 'cue', 'q25', 'q50', 'q100'],
        'pilot': ['off', 'q25', 'q50', 'zero'],
        'read': ['off', 'q50']}[armset]
uniform = ref / 'tables/fp_sw_w_const_p130_a100.npz'; cue = ref / 'tables/fp_sw_w_gain_p130_a100.npz'
table = {'off': 'NONE', 'cue': str(cue)}
spec = ';'.join(f'{arm}:{table.get(arm, str(uniform))}:{fault}:{sev}:{net}' for arm in arms)
env = dict(os.environ, MW_OUTD=str(d), MW_GROUPS='pvx', MW_NOWRITE='1', MW_NB='4', MW_W0='420', MW_W1='720', MW_SEED0='95700000', MW_MD_EPOCH_COUNTS='1', MW_STIM_UNFILTERED='1', MW_ABS130='q25:0.25;q50:0.5;q100:1;zero:0', MW_EXTRA_U=spec, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', DBS_THREADS='1', EVAL_GPU=str(gpu))
dbs = Path.home() / 'remote-work/ZFINAL_20261001/scratchpad/opt/dbs'
prov = d / 'prov'; prov.mkdir()
for dst, target in [(dbs / ('dbs_' + label + '.json'), d / 'evaluator.json'), (dbs / ('dbs_' + label + '.npz'), d / 'evaluator.npz'), (dbs / 'prov' / ('DBS_' + label), prov)]:
    dst.symlink_to(target, target_is_directory=target == prov)
args = ['nice', '-n', '10', 'taskset', '-c', str(gpu), sys.executable, str(src / 'dbs_eval_mechwire.py'), '--mode', 'mechwire', '--ckpt', ck, '--name', label, '--ceilchk_run', 'F2R4_pv_output_hypo_' + net, '--fault', 'pv_output_hypo', '--sev', '0.3', '--B', '64', '--checks', '1', '--sanity', '0', '--npz_lite', '1', '--save_current_fields', '1']
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
inputs = {str(x): sha(x) for x in (ck, cue, uniform, src / 'dbs_eval_mechwire.py', src / 'mechwire_core.py', ref / 'sweep_roster.txt', Path(__file__), parent, xplan)}
(d / 'command.json').write_text(json.dumps(dict(args=args, env={k: v for k, v in env.items() if k.startswith(('MW_', 'OMP', 'OPENBLAS', 'MKL', 'DBS_THREADS', 'EVAL_GPU'))}, inputs=inputs, parent_sha256=sha(parent), state=state, fault=fault, sev=sev, arms=arms), indent=2))
start = time.time()
with (d / 'run.log').open('w') as log:
    result = subprocess.run(args, cwd=src, env=env, stdout=log, stderr=subprocess.STDOUT)
(d / 'exit.json').write_text(json.dumps(dict(exit=result.returncode, seconds=time.time() - start)))
sys.exit(result.returncode)
