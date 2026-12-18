from pathlib import Path
import hashlib, json, os, subprocess, time
import numpy as np
from concurrent.futures import ThreadPoolExecutor

root=Path('/var/tmp/alexdoran_mdrel_20261125')
out=Path(__file__).resolve().parent
plan=out/'plan.json'
data=json.loads(plan.read_text())
nets=sorted(data['A8_PAIRED_HARM_20261124']['roster'])
launcher=(root/'mdrel_launch.sh').read_text()
def once(s,a,b):
    if s.count(a)!=1:raise ValueError(a)
    return s.replace(a,b)
launcher=once(launcher,'healthy|pv_output_hypo) ;;','healthy|pv_output_hypo|pyr_synaptic_gain_loss) ;;')
launcher=once(launcher,'--fault pv_output_hypo --sev 0.3','--fault "$STATE" --sev "$F_SEV"')
launcher=once(launcher,'--checks 1','--checks 0')
launcher=once(launcher,'F2R4_pv_output_hypo_$NET','F2R4_${STATE}_$NET')
a=launcher.index('EXTRA="W:NONE:');b=launcher.index('cd "$SRC"\nrc=0',a)
launcher=launcher[:a]+'''EXTRA="W:NONE:$FAULT:$F_SEV:$NET"
MDC=""; REL=""; BL=""
for rung in 0.25 0.5 1 2; do
   lab="R${rung//./p}"
   EXTRA="$EXTRA;$lab:NONE:$FAULT:$F_SEV:$NET"
   REL="${REL:+$REL;}$lab:$rung"
done
if [[ "$NET" == s1001 ]]; then
   EXTRA="$EXTRA;Z:NONE:$FAULT:$F_SEV:$NET;HW:NONE::0:$NET;HR1:NONE::0:$NET"; MDC="Z:0"; REL="$REL;HR1:1"
fi
'''+launcher[b:]
def run(n,gpu,core):
    cell=out/n
    if (cell/'exit_code.txt').is_file():
        assert (cell/'exit_code.txt').read_text().strip()=='0'
        return
    env=dict(os.environ,STATE='pyr_synaptic_gain_loss',NET=n,GPU=str(gpu),CORE=str(core),OUT=str(cell),LOG=str(out/(n+'.log')),PLAN=str(plan),DOSES='0',RELMATCHMEAN=data['scale'][n],SEED0='97636000',WIN0='0',WIN1='820',MDCOND_UNBLIND='1')
    with (out/(n+'.launch')).open('xb') as output:
        subprocess.run(['bash','-c',launcher],env=env,stdout=output,stderr=subprocess.STDOUT,check=True)
def validate():
    n='s1001'; d=out/n; arc=root/'roster'/f'{n}_healthy'
    pairs=[(d/'MW_s1001_W.npz',d/'MW_s1001_Z.npz'),(arc/'MW_s1001_W.npz',d/'MW_s1001_HW.npz'),(arc/'MW_s1001_R1.npz',d/'MW_s1001_HR1.npz')]
    for old,new in pairs:
        with np.load(old) as a,np.load(new) as b:
            for key in sorted((set(a.files)&set(b.files))-{'meta','route'}):
                assert np.array_equal(a[key],b[key]),(old,new,key)
    with np.load(d/'MW_s1001_R1.npz') as z:
        m=json.loads(str(z['meta'])); assert m['fault']=='pyr_synaptic_gain_loss' and m['sev']==data['A8_PAIRED_HARM_20261124']['roster'][n]['states'][m['fault']]['severity']
    (out/'identity.txt').write_text('E-E zero hook equals withholding. Intact withholding and active R1 match C42 arrays. Correct recurrent-fault severity.\n')
if __name__=='__main__':
    run('s1001',1,18)
    validate()
    for n in nets:
        if n!='s1001':run(n,1,18)
    (out/'done.txt').write_text(str(time.time())+'\n')
