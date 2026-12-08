from ..networks import latent_decode, latent_vectors
from ..evolution import delta
from ._local import choose, local_search

def latent_moves(trial, current, result, model):
    n = trial.job.n
    z=latent_vectors(model,trial.job,[current],trial.device)[0]
    u=trial.dec_rng.random((n,2))
    for scale in (.05,.12):
        v=delta(z,trial.rng,max(1,len(z)//8),scale)
        candidate=latent_decode(model,trial.job,v,trial.device,u)
        current,result=choose(current,result,candidate,trial)
    return current, result


def search(trial, model=None):
    local_search(trial, model, before=latent_moves if model is not None else None)
