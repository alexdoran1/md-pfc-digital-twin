#!/usr/bin/env python
"""mdcond_bind.py : binding receipt for the conductance outcome cells (asked for in CODEX_R67_CONDUCTANCE_SCORER_PREFLIGHT_20261125).
Run in ~/b12_b15_20261123/mdcond_run_20261124 when all 36 cells are terminal. Reads task arrays and metadata only: no choice, no score.
For every network and state: exit code; the eight arms present; each arm's seed0, n_trials, fault, severity, stimulus kind and reference table hash;
one digest over the task arrays cue, ctxhl, instructed_modality, lab that must be the same for all arms of the cell and for both states of the network;
the dose-0 arm equal to untreated on every common array; delivered conductance lines from the log; SHA-256 of every archive.
Writes score/eval_binding.json and score/eval_sha256sums.txt; prints a short summary."""
import os, re, json, glob, hashlib
import numpy as np

TASK = ('cue', 'ctxhl', 'instructed_modality', 'lab')
REFSHA = '98a162bedcc1b6d351c5eaa0f9db6eda3d2ee3ec12bbc4774a411891f8a3ddd9'
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
nets = sorted([l.split()[0] for l in open('roster_pv18.txt')], key=lambda n: int(n[1:]))
roster = json.load(open('roster18.json'))['A8_PAIRED_HARM_20261124']['roster']
out = {'cells': {}, 'networks': nets}; manifest = []; ok = True
for n in nets:
    doses = open('cal/%s_locked.txt' % n).read().split()
    want = ['W', 'Z', 'REF_filtconst', 'REFU'] + ['G' + d.replace('.', 'p') for d in doses]
    digs = {}
    for st in ('pv_output_hypo', 'healthy'):
        d = 'eval/%s_%s' % (n, st)
        rec = {'exit_code': open(d + '/exit_code.txt').read().strip(), 'arms': {}, 'doses': doses}
        have = sorted(os.path.basename(p)[len('MW_%s_' % n):-4] for p in glob.glob(d + '/MW_%s_*.npz' % n))
        rec['arms_present'] = have; rec['arms_as_registered'] = sorted(have) == sorted(want)
        tds = set()
        for a in have:
            p = d + '/MW_%s_%s.npz' % (n, a)
            with np.load(p, allow_pickle=False) as z:
                m = json.loads(str(z['meta'])); h = hashlib.sha256()
                for k in TASK:
                    x = z[k]; h.update(k.encode()); h.update(x.dtype.str.encode()); h.update(x.tobytes())
                nslot = int(z['lab'].shape[0])
            s = sha(p); manifest.append('%s  %s' % (s, p))
            r = {'seed0': m.get('seed0'), 'n_trials': m.get('n_trials'), 'slots': nslot, 'fault': m.get('fault'), 'sev': m.get('sev'), 'stim': m.get('stim'),
                 'stim_unfiltered': m.get('stim_unfiltered'), 'q_u': m.get('q_u'), 'md_hz': m.get('md_hz'), 'task_sha256': h.hexdigest(), 'sha256': s}
            if m.get('path'):
                r['table_sha256'] = sha(m['path'])
            rec['arms'][a] = r; tds.add(h.hexdigest())
        with np.load(d + '/MW_%s_W.npz' % n, allow_pickle=False) as w, np.load(d + '/MW_%s_Z.npz' % n, allow_pickle=False) as z:
            ks = [k for k in w.files if k in z.files and k != 'meta']
            rec['dose0_vs_untreated'] = {'n_common': len(ks), 'differ': [k for k in ks if w[k].tobytes() != z[k].tobytes()]}
        log = 'logs/eval_%s_%s.log' % (n, st)
        rec['delivered'] = [l.strip() for l in open(log, errors='replace') if l.startswith('[MDCOND] arm')]
        rec['hook_line'] = [l.strip() for l in open(log, errors='replace') if l.startswith('[MDCOND] model module')][:1]
        sev_want = roster[n]['states'][st]['severity']
        rec['one_task_digest'] = len(tds) == 1; rec['task_sha256'] = sorted(tds); digs[st] = sorted(tds)
        rec['checks'] = {'exit_0': rec['exit_code'] == '0', 'arms_as_registered': rec['arms_as_registered'], 'one_task_digest': rec['one_task_digest'],
                         'seed_97636000_all': all(r['seed0'] == 97636000 for r in rec['arms'].values()), 'n_256_all': all(r['n_trials'] == 256 and r['slots'] == 256 for r in rec['arms'].values()),
                         'severity_as_roster': all(float(r['sev']) == float(sev_want) for r in rec['arms'].values()),
                         'fault_as_state': all((r['fault'] or '') == ('' if st == 'healthy' else 'pv_output_hypo') for r in rec['arms'].values()),
                         'reference_table_pinned': all(rec['arms'][a].get('table_sha256') == REFSHA for a in ('REF_filtconst', 'REFU') if a in rec['arms']),
                         'reference_filtered_flag': rec['arms'].get('REF_filtconst', {}).get('stim_unfiltered') is False,
                         'dose0_equals_untreated': not rec['dose0_vs_untreated']['differ'],
                         'no_cap_engaged': all(('mean after cap' in l) and abs(float(re.search(r'dose\(mean before cap\) (\S+)', l).group(1)) - float(re.search(r'mean after cap (\S+)', l).group(1))) < 1e-6 for l in rec['delivered'])}
        rec['pass'] = all(rec['checks'].values()); ok = ok and rec['pass']
        out['cells']['%s_%s' % (n, st)] = rec
    same = digs['pv_output_hypo'] == digs['healthy']
    out.setdefault('same_task_both_states', {})[n] = same; ok = ok and same
out['pass'] = bool(ok)
os.makedirs('score', exist_ok=True)
json.dump(out, open('score/eval_binding.json', 'w'), indent=1)
open('score/eval_sha256sums.txt', 'w').write('\n'.join(manifest) + '\n')
bad = {c: [k for k, v in r['checks'].items() if not v] for c, r in out['cells'].items() if not r['pass']}
print('BINDING PASS', out['pass'], '| cells', len(out['cells']), '| archives', len(manifest), '| failing', bad, '| same task both states', all(out['same_task_both_states'].values()))
print('task digests distinct over all cells:', len({t for r in out['cells'].values() for t in r['task_sha256']}))
