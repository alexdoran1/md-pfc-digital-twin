"""Replay the archived C47 command with only the cortical gain vector held; no training."""
import hashlib, json, os, shutil, subprocess, sys
from pathlib import Path

root=Path(__file__).resolve().parent
previous=root.parent
pv=Path('/var/tmp/alexdoran_pvhold_20261125')
gain=Path.home()/'b12_b15_20261123/b13gain_source'
ref=json.loads((previous/'L4_C47_SEQ2.json').read_text())
roster={p[0]:p[1:] for p in (line.split() for line in (pv/'roster_ph.txt').read_text().splitlines())}
networks=sorted(ref['per_network'])
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(condition,exc):
    if not condition:
        raise ValueError(exc)
def run(n,card,pilot):
    out=root/f'out_c47gk_{n}'
    check(digest(gain/'mechwire_core.py')=='b9c4c3f0e6122cf65c92a1029f7e20d46f6e079f899e70fb69da2af0faf8e5dd',gain)
    check(digest(gain/'dbs_eval_mechwire.py')=='26ce2f66cbc7e435f2f092ee24ec21e37a21c06f17a3adcbb8e4a103fe5d13ce',gain)
    check(digest(pv/'sepctl_cell.sh')=='e3f8ac534b2f4046535caf90acac38e96fdeb28b3055b1e0f7ffd6f03ff61f01',pv)
    check(not out.exists(),out)
    check(shutil.disk_usage(root).free>3*2**30,'disk below 3 GiB')
    pid=subprocess.check_output(['nvidia-smi','-i',str(card),'--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    check(not pid,('occupied',card,pid))
    ck,_,outer_sev,ckhash=roster[n]
    old=previous/f'out_seq2rec_{n}'
    check(digest(ck)==ckhash and ckhash in (old/'hashes.txt').read_text(),n)
    F,U=(old/'extra_u_spec.txt').read_text().splitlines()[:2]
    ft,ut=F.split(':'),U.split(':')
    check(ft[:2]==['off','NONE'] and ut[0]=='md1const' and ft[2:]==ut[2:],n)
    check(digest(ut[1]) in (old/'hashes.txt').read_text(),ut[1])
    cmds=[F,U]
    if pilot:
        cmds += ['offself:'+F.split(':',1)[1], 'stimself:'+U.split(':',1)[1]]
    cmds+=['gainhold:'+U.split(':',1)[1]]
    spec=root/f'{n}_spec.txt'
    with spec.open('x') as f: f.write('\n'.join(cmds)+'\n')
    hold='off:rec;md1const:rec;offself:K:off;stimself:K:md1const;gainhold:K:off' if pilot else 'off:rec;gainhold:K:off'
    cmd=['bash',str(pv/'sepctl_cell.sh'),n,'c47gk','97526000','4',ck,outer_sev,str(card),{1:'8',2:'12'}[card],str(root),str(root/'redir'),str(spec)]
    env=dict(os.environ,MW_GAINPAT=hold,MW_SRC_IN=str(gain),MW_ROUTE_IN='',PYTHONDONTWRITEBYTECODE='1')
    for key in ['MW_ROUTE_SAVE','MW_SOMHOLD','MW_SOMIN','MW_MDCOND','MW_BLIND','MW_W0_IN','MW_W1_IN']:
        env.pop(key,None)
    subprocess.run(cmd,env=env,check=True)
    subprocess.run([sys.executable,str(root/'audit.py'),n],check=True)
if __name__=='__main__':
    mode,card=sys.argv[1],int(sys.argv[2])
    if mode=='pilot':
        run('s1001',card,True)
    elif mode=='roster':
        check((root/'s1001_audit.json').is_file(),'pilot qualification missing')
        for n in [n for n in networks if n!='s1001'][int(sys.argv[3])::2]:
            run(n,card,False)
    else:
        raise ValueError(mode)
