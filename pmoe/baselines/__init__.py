from math import isfinite
from time import perf_counter
from ..evolution import Trial, StopSearch
from . import ails_edts, rails_edts, lea_edts, ibga_edts, ils_edts, eheft_edts

_SEARCH = {
    "ails-edts": ails_edts.search,
    "rails-edts": rails_edts.search,
    "lea-edts": lea_edts.search,
    "ibga-edts": ibga_edts.search,
    "ils-edts": ils_edts.search,
    "eheft-edts": eheft_edts.search,
}
BASELINES = tuple(_SEARCH)


def search(method, trial, model=None):
    if method not in _SEARCH:
        raise ValueError(method)
    return _SEARCH[method](trial, model)


def run_baseline(method, job, seed, population, seconds, *, model=None, dvfs_levels=None):
    if method not in BASELINES:
        raise ValueError(f"Unknown baseline: {method}")
    if not isfinite(seconds) or seconds <= 0 or population < 1:
        raise ValueError("A positive finite time budget and a positive population are required.")
    uses_model = method in ("ails-edts", "lea-edts")
    if uses_model and model is None:
        raise ValueError(f"{method} requires its trained autoencoder.")
    tae = model if uses_model else None
    size = eheft_edts.population_size(population) if method == "eheft-edts" else population
    start = perf_counter()
    trial = Trial(job, seed, size, tae, "cpu", seconds, started_at=start, dvfs_levels=dvfs_levels)
    if trial.init_count == size:
        try:
            search(method, trial, tae)
        except StopSearch:
            pass
    return trial
