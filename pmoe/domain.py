from dataclasses import dataclass
import heapq
import numpy as np

EPS = 1e-8

@dataclass
class Job:
    key: str
    time: np.ndarray
    comm: np.ndarray
    low: np.ndarray
    idle: np.ndarray
    offset: np.ndarray
    cubic: np.ndarray
    deadline: float

    def __post_init__(self):
        self.n, self.m = self.time.shape
        if (self.comm.shape != (self.n, self.n) or self.n < 2 or self.m < 2
                or self.deadline <= 0 or np.any(self.time <= 0)
                or np.any((self.low <= 0) | (self.low > 1))):
            raise ValueError(f"Invalid instance {self.key}")
        self.incoming = [np.flatnonzero(self.comm[:, i] >= 0).astype(np.intp, copy=False)
                         for i in range(self.n)]
        self.outgoing = [np.flatnonzero(v >= 0).astype(np.intp, copy=False) for v in self.comm]

        self.precedence = [tuple((p, float(self.comm[p, t])) for p in ids.tolist())
                           for t, ids in enumerate(self.incoming)]
        self.successors = [tuple(ids.tolist()) for ids in self.outgoing]
        self.degree = np.array([len(v) for v in self.incoming],dtype=np.intp)
        order, depth = [], np.zeros(self.n)
        rem = self.degree.copy()
        ready = list(np.flatnonzero(rem == 0))
        while ready:
            i = ready.pop()
            order.append(i)
            for j in self.outgoing[i]:
                rem[j] -= 1
                depth[j] = max(depth[j], depth[i] + 1)
                if rem[j] == 0:
                    ready.append(j)
        if len(order) != self.n:
            raise ValueError(f"The instance {self.key} is cyclic")
        self.order = order
        self.rank = self.time.mean(axis=1)
        for t in reversed(order):
            if self.outgoing[t].size:
                s = self.outgoing[t]
                self.rank[t] += np.max(self.rank[s] + self.comm[t, s])
        d = self.deadline
        self.features = np.column_stack([
            np.log1p(self.time.min(1) * self.n/d),
            np.log1p(self.time.mean(1) * self.n/d),
            np.log1p(self.time.std(1) * self.n/d),
            self.degree / self.n,
            (self.comm >= 0).sum(axis=1) / self.n,
            depth / max(1, depth.max()),
            np.arange(self.n) / self.n,
            self.rank / self.rank.max(),
            np.full(self.n, self.m / 64),
        ]).astype(np.float32)

    def arrays(self):
        return (self.time, self.comm, self.low, self.idle, self.offset, self.cubic,
                np.asarray(self.deadline))


def score(job, machine, priority, code):
    
    n = job.n
    arr = (np.asarray(machine), np.asarray(priority), np.asarray(code))
    machine, priority, code = arr
    if (any(x.shape != (n,) or not np.isfinite(x).all() for x in arr)
            or not np.issubdtype(machine.dtype, np.integer)
            or np.any((machine < 0) | (machine >= job.m))
            or np.any((code < 0) | (code > 1))):
        raise ValueError("Invalid schedule decisions")
    frequency = job.low[machine] + (1-job.low[machine])*code
    duration = job.time[np.arange(n), machine] / frequency
    indeg, start, finish = job.degree.copy(), np.zeros(n), np.zeros(n)
    available = np.zeros(job.m)
    ready = [(-priority[i], i) for i in np.flatnonzero(indeg == 0).tolist()]
    heapq.heapify(ready)
    order = []
    while ready:
        _, i = heapq.heappop(ready)
        k = machine[i]
        bound = available[k]
        for p, delay in job.precedence[i]:
            bound = max(bound, finish[p] + (delay if machine[p] != k else 0.))
        start[i] = bound
        finish[i] = available[k] = bound + duration[i]
        order.append(i)
        for j in job.successors[i]:
            indeg[j] -= 1
            if indeg[j] == 0:
                heapq.heappush(ready, (-priority[j], j))
    ms = float(finish.max())
    idle = float(ms * job.idle.sum())
    active = float(((job.offset[machine] + job.cubic[machine] * frequency**3)*duration).sum())
    late = max(0., ms - job.deadline)
    penalty = late*job.m/2 + 2*n if late > EPS else 0.
    return {"energy": idle+active, "fitness": idle+active+penalty,
            "feasible": late <= EPS, "makespan": ms, "penalty": penalty,
            "idle_energy": idle, "active_energy": active,
            "machine": machine, "order": np.asarray(order), "frequency": frequency,
            "start": start, "finish": finish, "code": code}


def evaluate(job, x):
    m, p, f = np.split(x, 3)
    return score(job, np.minimum((m*job.m).astype(np.intp), job.m-1), p, f)


def encode(m, order, f, machines):
    priority = np.empty(len(m), dtype=np.float32)
    priority[order] = 1 - np.arange(len(m))/len(m)
    return np.concatenate(((m+.5)/machines, priority, f)).astype(np.float32)


def initializer(job, rng=None):
    
    n = job.n
    priority = job.rank / job.rank.max()
    if rng is not None:
        priority = priority + rng.uniform(0, .13, n)
    indeg = job.degree.copy()
    ready = [(-priority[i], i) for i in np.flatnonzero(indeg == 0).tolist()]
    heapq.heapify(ready)
    free = np.zeros(job.m)
    done = np.zeros(n)
    machine = np.zeros(n, dtype=np.intp)
    ids = np.arange(job.m,dtype=np.intp)
    order = []
    while ready:
        _, i = heapq.heappop(ready)
        avail = free.copy()
        for p, delay in job.precedence[i]:
            avail = np.maximum(avail, done[p] + delay*(ids != machine[p]))
        end = avail + job.time[i]
        jitter = rng.uniform(0, .15 * np.min(job.time[i]), job.m) if rng is not None else 0.
        k = int(np.argmin(end+jitter))
        done[i] = free[k] = end[k]
        machine[i] = k
        order.append(i)
        for j in job.successors[i]:
            indeg[j] -= 1
            if indeg[j] == 0:
                heapq.heappush(ready, (-priority[j], j))
    return encode(machine, np.asarray(order), np.ones(n), job.m)


def optimize_frequency(job, x, rng=None):
    best = evaluate(job, x)
    current = x.copy()

    k = best["machine"]
    lower = job.low[k]
    optimum = np.clip((job.offset[k]/(2*job.cubic[k]))**(1/3), lower, 1)
    lo = np.divide(optimum-lower, 1-lower, out=np.zeros_like(lower), where=lower < 1)
    for w in (.85, .65, .45, .25, .1, 0):
        cand = x.copy()
        ratio = w if rng is None else np.clip(w+rng.uniform(-.08,.08,job.n), 0, 1)
        cand[-job.n:] = lo + ratio*(1-lo)
        trial = evaluate(job, cand)
        if trial["feasible"] and (not best["feasible"] or trial["energy"] < best["energy"]):
            current, best = cand, trial
    return current
