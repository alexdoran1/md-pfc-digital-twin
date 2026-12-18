from pathlib import Path
import json, os, sys, subprocess, hashlib, time
import numpy as np
from concurrent.futures import ThreadPoolExecutor

base=Path('/var/tmp/alexdoran_mdrel_20261125')
out=Path(__file__).resolve().parent
src=base/'mdrel_launch.sh'
plan=Path.home()/'b12_b15_20261123/mdcond_run_20261124/roster18.json'
archive=json.loads((base/'CODEX_C42_HELDOUT_RECOUNT_20261125.json').read_text())['per_network']
owner=json.loads((base/'REL_ROSTER_20261125.json').read_text())
picks=owner['primary_pick']['picked']
assert len(picks)==18 and all(picks[n]==archive[n]['pick'] for n in picks)
degrees={n:owner['per_network'][n]['one_x_dose'] for n in picks}
text=src.read_text()
a=text.index('EXTRA="W:NONE:'); b=text.index('cd "$SRC"\nrc=0',a)
assert text.count('--pcoh_conflict 0.65 --checks 1')==1
text=(text[:a]+'''EXTRA="W:NONE:$FAULT:$F_SEV:$NET;HW:NONE::0:$NET"
MDC=""; BL=""; REL=""
if [[ "$PICK" != W ]]; then
    EXTRA="$EXTRA;$PICK:NONE:$FAULT:$F_SEV:$NET;H$PICK:NONE::0:$NET"
    REL="$PICK:$RUNG;H$PICK:$RUNG"
fi
'''+text[b:]).replace('--pcoh_conflict 0.65 --checks 1','--pcoh_conflict "$COH" --checks 0')
def archive_path(n,state,arm):
    return base/'roster'/f'{n}_{state}'/f'MW_{n}_{arm}.npz'
def session(n,level,gpu):
    cell=out/f'{n}_{level}'
    if (cell/'exit_code.txt').exists():
        assert (cell/'exit_code.txt').read_text().strip()=='0'
        return
    key=picks[n]; scale='0' if key=='W' else key[1:].replace('p','.')
    env=dict(os.environ,NET=n,STATE='pv_output_hypo',GPU=str(gpu),CORE=str([10,14][gpu]),OUT=str(cell),LOG=str(out/(cell.name+'.log')),DOSES='0',PICK=key,RUNG=scale,RELMATCHMEAN=str(degrees[n]),WIN0='420',WIN1='430',SEED0='97636000',COH='0.'+level,PLAN=str(plan),MDCOND_UNBLIND='1')
    with (out/(cell.name+'.launch')).open('xb') as log:
        subprocess.run(['bash','-c',text],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
def validate_pilot():
    n='s1001'; p=out/(n+'_65'); pick=picks[n]
    for new,state,old in [('W','pv_output_hypo','W'),('HW','healthy','W'),(pick,'pv_output_hypo',pick),('H'+pick,'healthy',pick)]:
        with np.load(archive_path(n,state,old)) as a,np.load(p/f'MW_{n}_{new}.npz') as b:
            for key in ['pred','lab','tc','ctxhl','cue','instructed_modality','batch_trajectory_sha1']:
                assert np.array_equal(a[key],b[key]), (n,new,key)
            assert np.array_equal(a['cnt'][:,420:430,:],b['cnt']), (new,'cnt')
    (out/'identity.txt').write_text('4 arms x 256 C42 decisions, labels, input identifiers, full batch trajectory hashes and 10 matching spike-count steps reproduced.\n')
def lane(gpu,pairs):
    for n,level in pairs:
        session(n,level,gpu)
if __name__=='__main__':
    session('s1001','65',0)
    validate_pilot()
    jobs=[(n,level) for n in sorted(picks) for level in ('55','80')]
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures=[executor.submit(lane,g,jobs[g::2]) for g in (0,1)]
        for fut in futures: fut.result()
    (out/'done.txt').write_text(str(time.time())+'\n')
