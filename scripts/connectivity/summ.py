import json,glob,numpy as np
from pathlib import Path

archive = Path(__file__).resolve().parents[2] / "data/archived/connectivity"
nets=["s456","s1013","s1014","s1018","s1022","s1023"]
def boot(v,n=5000,seed=20261123):
    v=np.array(v); rs=np.random.RandomState(seed); b=[np.median(rs.choice(v,len(v))) for _ in range(n)]; return np.percentile(b,[2.5,97.5])
def summ(tag,arm,key_ref="ref_gc_per_ens"):
    rows=[]
    for n in nets:
        f=archive / f"fc_{tag}_{n}.json"
        d=json.loads(f.read_text()); a=d["arms"][arm]
        ref=np.array(d[key_ref]); x=np.array(a["gc_per_ens"]); rm_r=np.array(a["gc_ratematched_ref"]); rm_a=np.array(a["gc_ratematched_arm"])
        eff=100*(x.mean()/ref.mean()-1); effm=100*(rm_a.mean()/rm_r.mean()-1)
        # within-network bootstrap over ensembles
        rs=np.random.RandomState(1); idx=[rs.randint(0,len(ref),len(ref)) for _ in range(2000)]
        be=[100*(x[i].mean()/ref[i].mean()-1) for i in idx]; ci=np.percentile(be,[2.5,97.5])
        rows.append(dict(net=n,eff=eff,ci=ci,effm=effm,ref=ref.mean(),arm=x.mean(),rate_e=a["rate_e"]/d["ref_rate_e"]-1,rate_pv=a["rate_pv"]/d["ref_rate_pv"]-1,cellratio=a["ens_cell_rate_ratio"]))
    return rows

if __name__ == "__main__":
    print("| Model MD suppression | Networks with lower connectivity | Median reduction, % | 95% network interval, % |")
    print("|---|---:|---:|---:|")
    for label, tag, arm in (("Whole delay", "S", "mdsil_delay"), ("Graded", "G", "uni0.15")):
        effect = -np.asarray([row["effm"] for row in summ(tag,arm)])
        lo,hi = boot(effect)
        print(f"| {label} | {(effect > 0).sum()}/{len(effect)} | {np.median(effect):.1f} | {lo:.1f}–{hi:.1f} |")
