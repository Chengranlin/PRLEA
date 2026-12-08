import numpy as np
from ._local import choose

def search(trial, model=None):
    n=trial.job.n
    generation=0
    while True:
        trial.check()
        size=len(trial.pop)
        source=trial.pop.copy()
        values=trial.values.copy()
        for i in range(size):
            a,b=trial.rng.integers(size,size=2)
            parent=source[a if values[a]<=values[b] else b]
            child=source[i].copy()


            lo,hi=(0,n) if generation%3==0 else (n,3*n)
            mask=trial.rng.random(hi-lo)<.5
            child[lo:hi]=np.where(mask,parent[lo:hi],child[lo:hi])
            loci=trial.rng.choice(np.arange(lo,hi),max(1,n//12),replace=False)
            child[loci]=trial.rng.random(len(loci))
            trial.pop[i],r=choose(trial.pop[i],{"fitness":trial.values[i]},child,trial)
            trial.values[i]=r["fitness"]
        generation+=1
