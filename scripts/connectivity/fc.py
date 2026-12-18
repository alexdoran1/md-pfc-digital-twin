# PREREG_MDOFF_SCHMITT_20261123 part (a): E-cell local functional connectivity (pairwise Granger) in the delay, per arm. CPU only.
import numpy as np, json, sys, os, zlib
F=os.environ["PAPER1_CONNECTIVITY_CAPTURES"].rstrip("/")+"/"
M=os.environ["PAPER1_CONNECTIVITY_RUN"].rstrip("/")+"/"
W0,W1=420,720; BIN=5; ORD=5; NENS=40; NSH=3
def path(net,arm):
    if arm=="intact": return F+f"LC_G3_{net}_intact.npz"
    if arm=="mdsil_delay": return F+f"LC_G3_{net}_mdsil_delay.npz"
    if arm=="mdsil_onset": return F+f"LC_G3_{net}_mdsil_onset.npz"
    if arm=="healthy": return F+f"PARN_G3_{net}_E13_healthy_20261112.npz"
    if arm.startswith("uni"): return F+f"PARN_G3_{net}_E13_md_excitability_uniform_{arm[3:]}_20261112.npz"
    if arm.startswith("part"): return F+f"PARN_G3_{net}_E13_md_excitability_{arm[4:]}_20261112.npz"
    if arm=="cpu0": return M+f"dumps/UP_G3_{net}_c0.npz"
    if arm.startswith("up"): return M+f"dumps/UP_G3_{net}_u{arm[2:].replace('.','p')}.npz"
def load(net,arm):
    z=np.load(path(net,arm)); return z["spike_e"][W0:W1].astype(np.float32), z["spike_pv"][W0:W1].astype(np.float32), z["rule"]
def binned(s):  # (300,T,n)->(T,60,n)
    T,n=s.shape[1],s.shape[2]; return s.reshape(300//BIN,BIN,T,n).sum(1).transpose(1,0,2)
def gc_ens(X, rule, rng_sh):
    """X (T,B,n) binned counts. returns mean pairwise GC (ordered pairs) after PSTH removal."""
    X=X.copy()
    for r in np.unique(rule):
        m=rule==r; X[m]-=X[m].mean(0,keepdims=True)
    T,B,n=X.shape
    Y=X[:,ORD:,:].reshape(-1,n)
    L=np.stack([X[:,ORD-k:B-k,:].reshape(-1,n) for k in range(1,ORD+1)],2)  # (N,n,ORD)
    V=np.concatenate([Y,L.reshape(len(Y),-1)],1); V=V-V.mean(0)
    C=V.T@V/len(V)
    iy=np.arange(n); il=lambda j:n+j*ORD+np.arange(ORD)
    out=np.zeros((n,n))
    for i in range(n):
        Sr=il(i); 
        res_r=C[i,i]-C[i,Sr]@np.linalg.solve(C[np.ix_(Sr,Sr)]+1e-9*np.eye(ORD),C[Sr,i])
        for j in range(n):
            if j==i: continue
            Sf=np.concatenate([il(i),il(j)])
            res_f=C[i,i]-C[i,Sf]@np.linalg.solve(C[np.ix_(Sf,Sf)]+1e-9*np.eye(2*ORD),C[Sf,i])
            out[i,j]=np.log(max(res_r,1e-12)/max(res_f,1e-12))
    return out[~np.eye(n,dtype=bool)].mean()
def gc_excess(S,idx,rule,rng):
    """S (300,T,n_all) spikes; idx ensemble. excess over trial-shuffle."""
    X=binned(S[:,:,idx]); obs=gc_ens(X,rule,None); sh=[]
    for _ in range(NSH):
        Xs=X.copy()
        for c in range(X.shape[2]): Xs[:,:,c]=X[rng.permutation(X.shape[0]),:,c]
        sh.append(gc_ens(Xs,rule,None))
    return obs-np.mean(sh)
def thin(S,keep,rng):  # per-cell binomial thinning of (300,T,n) by keep (n,)
    return (S*(rng.random(S.shape)<keep[None,None,:])).astype(np.float32)
def run(net,arms,ref):
    seed=zlib.crc32(net.encode())
    Er,Pr,rule=load(net,ref)
    cnt_ref=Er.sum((0,1)); elig=np.where(cnt_ref>=300)[0]
    rs=np.random.RandomState(seed); ens=[rs.choice(elig,13,replace=False) for _ in range(NENS)]
    res={"net":net,"ref":ref,"n_elig":int(len(elig)),"arms":{}}
    ref_ex=[gc_excess(Er,e,rule,np.random.RandomState(seed+1+k)) for k,e in enumerate(ens)]
    res["ref_gc_per_ens"]=ref_ex; res["ref_rate_e"]=float(Er.sum()/(Er.shape[1]*Er.shape[2]*0.6)); res["ref_rate_pv"]=float(Pr.sum()/(Pr.shape[1]*Pr.shape[2]*0.6))
    for arm in arms:
        Ea,Pa,rule_a=load(net,arm); assert (rule_a==rule).all()
        ex=[gc_excess(Ea,e,rule,np.random.RandomState(seed+1+k)) for k,e in enumerate(ens)]
        # rate matched: per cell thin whichever arm has more spikes to the lower count
        ca=Ea.sum((0,1)); cr=Er.sum((0,1)); lo=np.minimum(ca,cr)
        keep_a=np.where(ca>0,lo/np.maximum(ca,1),1.0); keep_r=np.where(cr>0,lo/np.maximum(cr,1),1.0)
        rt=np.random.RandomState(seed+99)
        exm_a=[];exm_r=[]
        for k,e in enumerate(ens):
            Sa=thin(Ea[:,:,e],keep_a[e],rt); Sr=thin(Er[:,:,e],keep_r[e],rt)
            ii=np.arange(len(e))
            exm_a.append(gc_excess(Sa,ii,rule,np.random.RandomState(seed+1+k))); exm_r.append(gc_excess(Sr,ii,rule,np.random.RandomState(seed+1+k)))
        res["arms"][arm]={"gc_per_ens":ex,"gc_ratematched_arm":exm_a,"gc_ratematched_ref":exm_r,
            "rate_e":float(Ea.sum()/(Ea.shape[1]*Ea.shape[2]*0.6)),"rate_pv":float(Pa.sum()/(Pa.shape[1]*Pa.shape[2]*0.6)),
            "ens_cell_rate_ratio":float(np.mean([ca[e].sum()/cr[e].sum() for e in ens]))}
        print(net,arm,"ref %.4f arm %.4f | matched ref %.4f arm %.4f"%(np.mean(ref_ex),np.mean(ex),np.mean(exm_r),np.mean(exm_a)),flush=True)
    return res
if __name__=="__main__":
    net=sys.argv[1]; ref=sys.argv[2]; arms=sys.argv[3].split(","); tag=sys.argv[4]
    json.dump(run(net,arms,ref),open(M+f"fc_{tag}_{net}.json","x"))
