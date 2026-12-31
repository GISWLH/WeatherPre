"""Pick M of the N ensemble members so that they stand for all N. No observation is used.
Criterion: pointwise Cramer distance between the distribution of the chosen members and that of all members, summed over places, weeks and fields. With D[i,j] = area-weighted sum of |x_i - x_j| it is 2 mean_{i in S, j} D - mean_{i,j in S} D - const: the part of the ordinary CRPS that a small sample adds. Each week and field gets the same weight (divided by its mean distance).
Same number of members from every model; exchange search from several random starts, fixed seed."""
import numpy as np
def dist(X,w): # X (N, points) torch tensor, w (points): weighted mean absolute difference between members, divided by its mean
    import torch
    D=torch.cdist((X*w)[None],(X*w)[None],p=1)[0].double().cpu().numpy(); return D/D[np.triu_indices(len(D),1)].mean()
def pick(D,group,per,starts=24,seed=0,pairs=False):
    """D (N,N); group (N,) model of each member; per members from each model; pairs: whole mirrored pairs (members 2k, 2k+1)"""
    if pairs: # one item = one pair
        n=len(D)//2; E=D.reshape(n,2,n,2).mean((1,3)); a=D.reshape(n,2,-1).mean((1,2)); g=group[::2]; k=per//2
    else: E=D; a=D.mean(1); g=group; k=per
    G=np.unique(g); M=k*len(G); rg=np.random.default_rng(seed); best=(np.inf,None); f=lambda s:2*a[s].mean()-E[np.ix_(s,s)].mean()
    for _ in range(starts):
        s=np.concatenate([rg.choice(np.flatnonzero(g==q),k,replace=False) for q in G]); v=f(s)
        while True:
            r=E[:,s].sum(1); T=r[s].sum(); gain=(0,None)
            for p,i in enumerate(s): # exchange i for j of the same model
                J=np.setdiff1d(np.flatnonzero(g==g[i]),s); new=2*(a[s].sum()-a[i]+a[J])/M-(T-2*r[i]+E[i,i]+2*(r[J]-E[J,i])+E[J,J])/M**2; q=int(new.argmin())
                if new[q]-v<gain[0]-1e-12: gain=(new[q]-v,(p,J[q]))
            if gain[1] is None: break
            s[gain[1][0]]=gain[1][1]; v=f(s)
        if v<best[0]: best=(v,np.sort(s))
    s=best[1]; return (np.sort(np.concatenate([2*s,2*s+1])) if pairs else s),best[0]
