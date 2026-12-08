from collections import Counter
from time import perf_counter

import numpy as np
import torch

from .domain import evaluate, initializer
from .networks import PMoE, latent_decode, latent_vectors


OPERATORS = ("one_point_cross", "one_point_mutation", "two_point_cross",
             "multi_point_mutation", "iterated_local_search", "simulated_annealing",
             "sparrow", "earliest_completion", "frost", "levy")
METHODS = ("prlea", "single-policy-dual", "pmoe-original", "uniform-dual",
           "original-ea", "eft-init")


class StopSearch(Exception):
    pass


def delta(x, rng, count, scale=.13):
    out = x.copy()
    loci = rng.choice(len(x), min(count,len(x)),replace=False)
    out[loci] += rng.normal(0,scale,len(loci))
    return np.clip(out, 0, 1).astype(np.float32)


def transform(op, x, population, i, fitness, rng, oracle):
    
    d = len(x)
    k = len(population)
    best = population[int(np.argmin(fitness))]
    other = population[(i+int(rng.integers(1,k))) % k] if k>1 else x
    if op == 0:
        split = int(rng.integers(1,d)) if d>1 else 1
        return oracle(np.concatenate([x[:split],other[split:]]))
    if op == 1:
        y = x.copy()
        y[int(rng.integers(d))] = rng.random()
        return oracle(y)
    if op == 2:
        a,b = sorted(rng.choice(d+1,2,replace=False))
        y = x.copy()
        y[a:b] = other[a:b]
        return oracle(y)
    if op == 3:
        return oracle(delta(x,rng,max(2,d//5)))
    if op == 4:
        current = oracle(delta(x,rng,max(2,d//8),.22))
        for _ in range(2):
            this = oracle(delta(current[0],rng,1,.06))
            if this[2]["fitness"] < current[2]["fitness"]:
                current = this
        return current
    if op == 5:
        initial = oracle(x)
        current = initial
        for temperature in (.07,.03):
            this = oracle(delta(current[0],rng,max(1,d//6),.12))
            relative = (this[2]["fitness"]-current[2]["fitness"])/max(current[2]["fitness"],1e-8)
            if relative <= 0 or rng.random() < np.exp(-relative/temperature):
                current = this
        return current
    if op == 6:
        rank = np.flatnonzero(np.argsort(fitness,kind="stable") == i)[0]
        if rank < max(1,k//3):
            y = x*np.exp(-(rank+1)/(max(1,k)*rng.uniform(1,4)))
        else:
            y = best + rng.normal(0,.45,d)*np.abs(x-best)
        return oracle(np.clip(y,0,1))
    if op == 7:


        trial = [oracle(delta(x,rng,max(1,d//8),.18)) for _ in range(3)]
        return min(trial,key=lambda item:item[2]["makespan"])
    if op == 8:
        y = x + rng.uniform(-.5,.5,d)*(best-x)
        inherit = rng.random(d)<.12
        y[inherit] = best[inherit]
        return oracle(np.clip(y,0,1))
    if op == 9:
        beta = 1.5

        sigma = .6965745025576968
        jump = rng.normal(0,sigma,d)/np.maximum(np.abs(rng.normal(size=d)),1e-12)**(1/beta)
        return oracle(np.clip(x+.06*jump,0,1))
    raise ValueError(f"Invalid operator {op}")


class Trial:
    def __init__(self, job, seed, population, tae, device, seconds=None, started_at=None, dvfs_levels=None):
        self.t0 = perf_counter() if started_at is None else started_at
        self.end = self.t0+seconds if seconds is not None else float("inf")
        self.job, self.tae, self.device = job, tae, device
        self.dvfs_levels = dvfs_levels
        self.init_rng = np.random.default_rng(seed)
        self.rng = np.random.default_rng(np.random.SeedSequence([seed,17]))
        self.dec_rng = np.random.default_rng(np.random.SeedSequence([seed,29]))
        self.policy_rng = np.random.default_rng(np.random.SeedSequence([seed,41]))
        self.evals = self.accepted_evals = self.feasible_evals = 0
        self.best = None
        self.best_at = None
        self.best_candidate = None
        self.action_hist = Counter()
        self.init_count, self.stalls, self.last_improvement = 0, 0, 0.
        self.deadline = job.deadline
        self.pop, self.values = [], []
        try:
            for i in range(population):
                self.check()
                original = initializer(job,self.init_rng if i else None)
                if i:

                    original[-job.n:] *= self.init_rng.uniform(.68,1.)
                result = self.oracle(original)
                if i == 0:
                    initial = original
                    for frequency in (.9,.8,.7,.6,.5,.4,.3,.2,.1,0.):
                        proposal = initial.copy()
                        proposal[-job.n:] = frequency
                        candidate = self.oracle(proposal)
                        if ((candidate["feasible"] and not result["feasible"])
                                or (candidate["feasible"]==result["feasible"]
                                    and candidate["fitness"]<result["fitness"])):
                            original,result=proposal,candidate
                self.pop.append(original)
                self.values.append(result["fitness"])
        except StopSearch:
            pass
        self.pop, self.values = np.array(self.pop), np.array(self.values)
        self.init_count = len(self.pop)

    def check(self):
        if perf_counter() >= self.end:
            raise StopSearch

    def oracle(self, x):
        self.check()
        if self.dvfs_levels:
            x = x.copy()
            unit = self.dvfs_levels - 1
            x[-self.job.n:] = np.floor(x[-self.job.n:]*unit+.5)/unit
        result = evaluate(self.job,x)
        self.evals += 1
        stamp = perf_counter()
        if stamp >= self.end:
            raise StopSearch
        self.accepted_evals += 1
        if self.best_candidate is None or result["fitness"] < self.best_candidate["fitness"]:
            self.best_candidate = result
        if result["feasible"]:
            self.feasible_evals += 1
            if self.best is None or result["energy"] < self.best["energy"]:
                self.best = result
                self.best_at = stamp-self.t0
        return result

    def state(self, progress):
        v = self.values
        baseline = max(v.mean(),1e-9)
        return np.asarray([self.job.n/527,self.job.m/64,np.clip(progress,0,1),
                           v.std()/baseline, v.min()/baseline, self.pop.std(axis=0).mean(),
                           min(self.stalls/10,1.), self.last_improvement,
                           self.feasible_evals/max(1,self.accepted_evals)],dtype=np.float32)

    def step(self, action, dual=True):
        self.check()
        share, original, latent = action
        ranking = np.argsort(self.values,kind="stable")
        count = max(1,min(len(ranking)-1,int(round(share*len(ranking))))) if dual else 0
        self.action_hist[f"{share:.2f}/{OPERATORS[original]}/{OPERATORS[latent]}" if dual
                         else OPERATORS[original]] += 1
        old = self.values.copy()
        for group, operator, is_latent in ((ranking[:count],latent,True),(ranking[count:],original,False)):
            if not len(group):
                continue
            self.check()
            population = self.pop[group].copy()
            values = self.values[group].copy()
            if is_latent:
                population = latent_vectors(self.tae,self.job,population,self.device)
            for i, original_idx in enumerate(group):
                self.check()
                uniform = self.dec_rng.random((self.job.n,2)) if is_latent else None

                def oracle(vector):
                    self.check()
                    candidate = latent_decode(self.tae,self.job,vector,self.device,uniform) if is_latent else vector
                    return vector,candidate,self.oracle(candidate)

                _, offspring, assessed = transform(operator,population[i],population,i,values,self.rng,oracle)
                if assessed["fitness"] < self.values[original_idx]:
                    self.values[original_idx] = assessed["fitness"]
                    self.pop[original_idx] = offspring
        improvement = (old-self.values)/np.maximum(old,1e-8)
        self.last_improvement = float(improvement.mean())
        self.stalls = 0 if self.last_improvement > 1e-12 else self.stalls+1
        return self.last_improvement

    def method_step(self, method, model, progress):
        if method in ("original-ea","uniform-dual"):
            action = PMoE.action(self.policy_rng.integers(300))
        else:
            with torch.inference_mode():
                p,_,_ = model(torch.as_tensor(self.state(progress),device=self.device)[None])
                probability = p[0].cpu().numpy().astype(np.float64)
                action = PMoE.action(self.policy_rng.choice(len(probability),p=probability/probability.sum()))
        return self.step(action, method not in ("pmoe-original","original-ea"))
