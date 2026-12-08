from ._local import choose, local_search
from .ails_edts import latent_moves

def priority_move(trial, current, result, model):
    n = trial.job.n
    k=int(trial.rng.integers(n))
    inc,out=trial.job.incoming[k],trial.job.outgoing[k]
    a,b=(int(inc[0]) if len(inc) else 0),(int(out[0]) if len(out) else 0)
    lo,hi=sorted((a,b))
    r=int(trial.rng.integers(lo,hi+1))
    new=current.copy()
    new[[k,r]]=new[[r,k]]
    new[[n+k,n+r]]=new[[n+r,n+k]]
    current,result=choose(current,result,new,trial)
    return current, result


def search(trial, model=None):
    local_search(trial, model, before=latent_moves if model is not None else None, after=priority_move)
