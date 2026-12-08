from ._local import local_search
from .ails_edts import latent_moves

def search(trial, model=None):
    local_search(trial, model, before=latent_moves if model is not None else None)
