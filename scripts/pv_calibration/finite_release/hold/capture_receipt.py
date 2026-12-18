"""D4 capture qualification; reads intervention telemetry and controls before cohort outcome scoring."""
import hashlib, json, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base))
from finite_release_hold import roster, pilot, owner, settings, digest
def stamp(t): return datetime.fromtimestamp(t,timezone.utc).isoformat()
def capture(n):
    d=base/n
    owner.sidecar(d,n)
    with owner.arm(d,n,'W') as f,owner.arm(d,n,'U') as u,owner.arm(d,n,'B') as b:
        owner.equals(f,u,owner.pairkeys);owner.equals(f,b,owner.pairkeys)
        for z in (f,u,b):owner.health(z)
        nr=int(sum(json.loads(str(f['meta']))['ncell'][:4]))
        owner.equals(f,b,['d4_donor_sha256','g','gcell','gp_Emean','gp_Espread'])
        owner.equals(u,b,['d4_delivery','d4_command'])
        k=b['d4_k_check'].tolist();delivery=b['d4_delivery'].tolist();command=u['d4_command']
        assert k==[256*820*nr,0] and b['gainpat'].tolist()==[0.,3280.,4.,0.]
        assert delivery[:2]==[3280,256] and delivery[3]==0 and command.shape==(256,820)
        assert np.isfinite(u['d4_realised_current']).all() and np.isfinite(b['d4_realised_current']).all()
        mult=settings(n)['dose']
        assert (not command.any())==(mult==0);zero=None
        if mult==0:
            assert not u['d4_realised_current'].any() and not b['d4_realised_current'].any()
            zero=[owner.identity(f,u),owner.identity(f,b)]
        arrays=sorted(d.glob('MW_*.npz'))
        expected={'W','U','B'}|({'Fself','Uself','R0','Low'} if n in pilot else set())
        assert {p.stem.split('_')[-1] for p in arrays}==expected
        return dict(cell=str(d),dose_multiplier=mult,exit_code=0,started_utc=stamp((base/(n+'.launch')).stat().st_ctime),
                    finished_utc=stamp((d/'exit_code.txt').stat().st_mtime),full_cell_K_count_and_max_error=k,
                    command_hash=hashlib.sha256(command.tobytes()).hexdigest(),command_equal_every_substep=True,
                    command_calls_MD_cells_Erev_broadcast_error=delivery,
                    donor_sha256_batches=f['d4_donor_sha256'].tolist(),zero_matching_WU_WB_arrays=zero,
                    raw_files={str(p):digest(p) for p in arrays})
while any(not (base/n/'exit_code.txt').is_file() for n in roster):
    if not Path('/proc/2185851').exists():raise RuntimeError('capture supervisor exited early')
    time.sleep(20)
rows={n:capture(n) for n in roster}
for _ in range(60):
    active=subprocess.check_output(['nvidia-smi','-i','3','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    if not active:break
    time.sleep(1)
output=dict(stamp_utc=stamp(time.time()),gate_sha256=digest(base/'D4_GATE.json'),assignment=json.loads((base/'D4_ASSIGNED_DEVICE.json').read_text()),
            workpc_gpu3_compute_pids=active.split(),gpu3_idle=(not active),n=len(rows),raw_count=sum(len(v['raw_files']) for v in rows.values()),
            audit_sha256=digest(Path(__file__)),network_cells=rows,parity_requirement='C74 original free and finite-release arms must match on every network before scoring')
with (base/'D4_CAPTURE_ONLY.json').open('x') as fh:json.dump(output,fh,indent=2)
print('capture qualification',output['n'],output['raw_count'],'gpu3_idle',output['gpu3_idle'],flush=True)
