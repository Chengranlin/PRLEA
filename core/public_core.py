from dataclasses import dataclass
import hashlib

import numpy as np

try:
    from numba import njit
except ImportError:
    def njit(**kwargs):
        return lambda function: function


@dataclass
class Job:
    name: str
    ct: np.ndarray
    st: np.ndarray
    predecessors: np.ndarray
    low: np.ndarray
    idle: np.ndarray
    offset: np.ndarray
    cubic: np.ndarray
    deadline: float

    @property
    def n(self):
        return self.ct.shape[0]

    @property
    def m(self):
        return self.ct.shape[1]

    @property
    def shape_name(self):
        return f"{self.name[:-2]}_{self.n}_{self.m}"

    def arrays(self):
        return self.ct, self.st, self.predecessors, self.low, self.idle, self.offset, self.cubic, self.deadline

    def fingerprint(self):
        h = hashlib.sha256()
        for x in self.arrays():
            a = np.ascontiguousarray(x)
            h.update(str((a.shape, a.dtype.str)).encode())
            h.update(a.tobytes())
        return h.hexdigest()


@njit(cache=True)
def decoded_score(machine, keys, freq_code, ct, comm, pred, low, idle, offset, cubic, deadline):
    
    n, m = ct.shape
    priority = np.argsort(keys, kind="mergesort")
    done = np.zeros(n, np.bool_)
    order = np.empty(n, np.int64)
    finish = np.zeros(n)
    available = np.zeros(m)
    active = 0.
    count = 0
    while count < n:
        previous = count
        for idx in priority:
            if done[idx]:
                continue
            k = machine[idx]
            if k < 0 or k >= m:
                raise ValueError("Invalid processor")
            ready = True
            begin = available[k]
            for src in pred[idx]:
                if src < 0:
                    continue
                if not done[src]:
                    ready = False
                    break
                begin = max(begin, finish[src] + (comm[src,idx] if machine[src] != k else 0.))
            if not ready:
                continue
            f = low[k] + (1.-low[k])*freq_code[idx]
            dt = ct[idx,k]/f
            finish[idx] = begin + dt
            available[k] = finish[idx]
            active += (offset[k] + cubic[k]*f**3)*dt
            done[idx] = True
            order[count] = idx
            count += 1
        if count == previous:
            raise ValueError("Invalid DAG")
    span = available.max()
    energy = active + span*idle.sum()
    fit = energy + ((span-deadline)*m/2 + 2*n if span > deadline else 0.)
    return fit, energy, span, order


@njit(cache=True)
def batch_scores(pop, ct, comm, pred, low, idle, offset, cubic, deadline):
    
    n, m = ct.shape
    out = np.empty((len(pop), 3))
    for i in range(len(pop)):
        x = pop[i]
        machine = np.ceil(x[:n]*m).astype(np.int64)-1
        keys = np.argsort(x[n:2*n], kind="mergesort")
        fit, energy, span, _ = decoded_score(machine, keys, x[2*n:], ct, comm, pred, low, idle, offset, cubic, deadline)
        out[i] = (fit, energy, span)
    return out


def phenotype(job, x):
    n = job.n
    m = np.ceil(x[:n]*job.m).astype(np.int64)-1
    keys = np.argsort(x[n:2*n], kind="stable")
    fit, energy, span, order = decoded_score(m, keys, x[2*n:], *job.arrays())
    return m, order, fit, energy, span
