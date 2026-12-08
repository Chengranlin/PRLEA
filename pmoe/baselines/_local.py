import numpy as np
from ..evolution import delta

def edit_section(x,n,section,kind,rng):
    y=x.copy()
    v=y[n*section:n*(section+1)]
    a,b=sorted(rng.choice(n,2,replace=False).tolist())
    if kind=="swap":
        v[a],v[b]=v[b],v[a]
    elif kind=="insert":
        value=v[b]
        v[a+1:b+1]=v[a:b].copy()
        v[a]=value
    else:
        v[a]=rng.random()
    return y


MOVES = [(0,"swap"),(0,"insert"),(0,"mut"),
         (1,"swap"),(1,"insert"),(2,"swap"),(2,"insert"),(2,"mut")]


def choose(current,result,new,trial):
    tested=trial.oracle(new)
    return (new,tested) if tested["fitness"]<result["fitness"] else (current,result)

def local_search(trial, model=None, before=None, after=None):
    n=trial.job.n
    i=int(np.argmin(trial.values))
    current=trial.pop[i].copy()
    result=trial.oracle(current)
    best=current.copy()
    best_fit=result["fitness"]
    t=0
    while True:
        trial.check()
        if before is not None:
            current, result = before(trial, current, result, model)
        for section,kind in MOVES:
            for _ in range(3):
                new=edit_section(current,n,section,kind,trial.rng)
                current,result=choose(current,result,new,trial)
        if after is not None:
            current, result = after(trial, current, result, model)
        if result["fitness"]<best_fit:
            best,best_fit=current.copy(),result["fitness"]
        t+=1
        if t%3==0:
            current=delta(best,trial.rng,max(2,n//5),.20)
            result=trial.oracle(current)
