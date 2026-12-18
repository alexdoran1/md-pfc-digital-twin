"""Stage source-identical B13 with the existing C60 GainPat hooks for C78."""
import ast
from pathlib import Path

home = Path.home() / 'b12_b15_20261123'
clock = home / 'b13_source'
gain = home / 'mdgain_source_20261125'
root = Path('/var/tmp/alexdoran_paper1_lane3_20261126')
dest = root / 'c78_source'
dest.mkdir(exist_ok=True)
old = Path('/var/tmp/alexdoran_paper1_finish_20261126/evaluate_hold.py')
wrapper = old.read_text()
reference = (gain / 'mechwire_core.py').read_text()
core = (clock / 'mechwire_core.py').read_text()


def insert_before(text, anchor, new):
    assert text.count(anchor) == 1, anchor
    return text.replace(anchor, new + anchor)


def insert_after(text, anchor, new):
    assert text.count(anchor) == 1, anchor
    return text.replace(anchor, anchor + new)


def cut(text, begin, end):
    i = text.index(begin)
    return text[i:text.index(end, i)]


classes = cut(reference, 'def gp_install_cgr(', 'def lfilt(')
start = '    # [GAINPAT port 2026-11-25'
setup = cut(reference, start, '    @contextlib.contextmanager\n    def sess')
assert classes.count('class GainPat(') == classes.count('class _GainPatOff(') == 1
core = insert_before(core, 'def run_mode(C):', classes)
core = insert_before(core, '    @contextlib.contextmanager\n    def sess(fault, sev, ustim, dev):', setup)
core = insert_after(core, "    def run_arm(label, fault, sev, ustim, dev_amp, seed0, nb, save=True, quiet=False):\n        \"\"\"one arm on trials seed0 + j; returns dict of per-trial arrays (delay window)\"\"\"\n", '        GP.begin(label)\n')
core = insert_after(core, '                MW.reset(TSUB, B); MW.on = True\n', '                GP.batch(j, TSUB, B)\n')
core = insert_before(core, '        D = {k: np.concatenate(v, 0) for k, v in acc.items()}\n', '            GP.batch_end()\n')
core = insert_before(core, "        if max(D['rec_rel'][1], D['rec_rel'][3], D['rec_rel'][4], D['rec_rel'][5]) > 1e-3:", '        GP.end(D)\n')
evaluator = (clock / 'dbs_eval_mechwire.py').read_text()

new_mode = '''def run_absolute(net, gpu, pilot):
 # Reuse the published C59 amplitude table, clock, inputs, seed and ordinary outputs.
 clock = Path('/var/tmp/alexdoran_paper1_finish_20261126')
 import argparse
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

'''
new_mode = new_mode.replace(' import argparse\n', '')
wrapper = insert_before(wrapper, 'def audit():', new_mode)
wrapper = wrapper.replace('def audit():', 'def audit(audit_source=src):')
wrapper = wrapper.replace('sys.path.insert(0,str(src))','sys.path.insert(0,str(audit_source))')
wrapper = wrapper.replace("sys.argv=[str(src/'dbs_eval_mechwire.py')]", "sys.argv=[str(audit_source/'dbs_eval_mechwire.py')]")
wrapper = insert_before(wrapper, " else:run_net(sys.argv[1],sys.argv[2],sys.argv[3]=='pilot')",
""" elif sys.argv[1]=='audit_absolute':audit(base/'c78_source')
 elif sys.argv[4:]==['--waveform','absolute130']:run_absolute(sys.argv[1],sys.argv[2],sys.argv[3]=='pilot')
""")
for target,text in ((dest/'mechwire_core.py',core),(dest/'dbs_eval_mechwire.py',evaluator),(root/'evaluate_hold.py',wrapper)):
    ast.parse(text, filename=str(target))
    target.write_text(text)

