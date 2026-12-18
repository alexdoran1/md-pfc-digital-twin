#!/usr/bin/env python3
"""rel_roster_doses.py OUT : write "NET PICKDOSE ONEX" per network for the finite-release roster.
PICKDOSE is each network's own C40 choice, taken from the recounted pick artifact so the reference arm replays the archive exactly
(0 where C40 chose withholding). ONEX is that network's 1x conductance, taken as the SECOND SMALLEST of the four archive G arm
labels, not recomputed from the calibration file, because the labels are rounded and a recomputed value would not name an existing
arm. When the pick already is 1x the two are equal and the queue runs one reference arm."""
import json, os, glob, re, sys
R = os.path.expanduser('~/b12_b15_20261123/mdcond_run_20261124')
d = json.load(open('/var/tmp/alexdoran_qtr_20261125/PQ_PICK1_RECHECK_20261125.json'))
rows = []
for n in d['networks']:
    labs = sorted({re.match(r'MW_%s_(G[0-9p]+)\.npz$' % n, os.path.basename(p)).group(1)
                   for p in glob.glob(os.path.join(R, 'eval', '%s_pv_output_hypo' % n, 'MW_%s_G*.npz' % n))},
                  key=lambda k: float(k[1:].replace('p', '.')))
    assert len(labs) == 4, (n, labs)
    one = labs[1][1:].replace('p', '.')                     # 0.5x, 1x, 2x, 3x -> index 1 is 1x
    pk = d['picked_label_and_dose'][n]
    pick = '0' if pk['dose'] == 0 else pk['label'][1:].replace('p', '.')
    if pick != '0' and abs(float(pick) / float(one) - 1.0) < 0.01:
        pick = one                                          # the same rung with a differently rounded label: one reference arm
    rows.append('%s %s %s' % (n, pick, one))
open(sys.argv[1], 'w').write('\n'.join(rows) + '\n')
narm = sum(1 + (1 if r.split()[1] in ('0', r.split()[2]) else 2) + 4 for r in rows) * 2
print('\n'.join(rows))
print('cells 36  arms %d  estimate at 45 s per arm %.2f GPU-hours' % (narm, narm * 45 / 3600.0))
