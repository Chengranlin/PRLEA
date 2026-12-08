from time import perf_counter
import hashlib

import numpy as np
import torch

from core.public_core import batch_scores,phenotype
from core.search import Trial, TimedOut
from core.operators import Group,regular
from placement import construct,descend_piece,fixed_score,processing_tables,topological


CONFIGS={
    "codec":dict(gap=32,parents=2,passes=0,trust=.22),
    "light":dict(gap=48,parents=2,passes=1,trust=.22),
    "active":dict(gap=20,parents=3,passes=2,trust=.32),
}


def repair_sequence(prediction,parent_order):
    n=len(parent_order)
    result=np.full(n,-1,dtype=np.int64)
    seen=np.zeros(n,dtype=bool)
    for i,t in enumerate(prediction):
        if 0<=t<n and not seen[t]:
            result[i]=t
            seen[t]=True
    result[result<0]=parent_order[~seen[parent_order]]
    return result


def priority(order):
    inverse=np.empty(len(order),np.int64)
    inverse[order]=np.arange(len(order))
    return inverse


def encode_decisions(machines,order,code,m):

    n=len(order)
    return np.r_[(machines+.5)/m,(order+.5)/n,code]


class RepairedTrial(Trial):
    def __init__(self, job, seed, actor, models, seconds, variant, policy="actor", *, number, prior, q, smatrix):
        super().__init__(job, seed, actor, models, seconds, number=number, prior=prior, q=q, smatrix=smatrix)
        self.variant,self.policy=variant,policy
        self.proposals=self.accepted=self.z_uses=0

    def ranks(self):
        j=self.job
        topo=topological(np.arange(j.n,dtype=np.float64),j.predecessors)
        cost=j.ct.mean(axis=1)
        for t in topo[::-1]:
            succ=np.flatnonzero(j.st[t]>=0)
            if len(succ):
                cost[t]+=np.max(cost[succ]+j.st[t,succ])
        return priority(np.argsort(-cost,kind="stable"))

    @torch.inference_mode()
    def codes(self,parents):
        j=self.job
        bank=[]
        for gene in parents:
            mach,order,*_=phenotype(j,gene)
            item=dict(machine=mach,order=order)
            for kind,t in (("aco",mach),("seq",order)):
                self.check()
                item[kind]=self.models[kind].reduce(t+1)
            bank.append(item)
        return bank

    @torch.inference_mode()
    def rankings(self,item,mate,kind,limit):
        z,decoder=item[kind]
        donor=mate[kind][0]
        noise=self.rng.normal(size=z.shape).astype(np.float32)
        scale=max(.07,float(z.std())*.14)
        child=z + (.25+.5*self.rng.rand())*(donor-z) + torch.from_numpy(noise)*scale
        self.z_uses+=1

        logits=self.models[kind].decode(child,decoder)[0,:-1,:limit].detach().numpy()
        if kind=="seq":
            return logits.argmax(axis=1)
        return np.argsort(-logits,axis=1,kind="stable")[:,:min(3,limit)].copy()

    def propose(self,base,item,mate,reconstruction,preferred,setting,index):
        j=self.job
        n,m=j.n,j.m
        rng=self.rng
        parent_order=item["order"]
        selection=repair_sequence(reconstruction,parent_order)
        r0=priority(parent_order)
        r1=priority(selection)
        trust=setting["trust"]
        weights=(1-trust)*r0+trust*r1
        if index==0 or rng.rand()<.35:
            weights=.52*weights+.48*self.graph_rank
        order=topological(weights+rng.uniform(0,.045*n,n),j.predecessors)
        old=item["machine"]
        code=base[2*n:].copy()
        if setting["passes"]==0:
            child=old.copy()
            mask=rng.random_sample(n)<trust
            child[mask]=preferred[mask,0]
            return encode_decisions(child,order,code,m)
        dt,active=processing_tables(code,j.ct,j.low,j.offset,j.cubic)
        weight=(.2,.8,2.8,8.)[(self.triggers+index)%4]
        candidate=construct(order,old,preferred,dt,active,j.st,j.predecessors,j.idle,weight,trust)
        best=fixed_score(order,candidate,dt,active,j.st,j.predecessors,j.idle,j.deadline)[0]

        saved=fixed_score(parent_order,old,dt,active,j.st,j.predecessors,j.idle,j.deadline)[0]
        if saved<best:
            order,candidate=parent_order,old.copy()
        self.local_calls+=2
        top=min(m,3)
        fastest=np.argsort(dt,axis=1,kind="stable")[:,:top]
        cheapest=np.argsort(active,axis=1,kind="stable")[:,:top]
        spare=rng.randint(m,size=(n,2))
        alternatives=np.ascontiguousarray(np.column_stack((preferred,fastest,cheapest,mate["machine"],spare)),dtype=np.int64)
        for _ in range(setting["passes"]):
            visit=rng.permutation(n)
            for start in range(0,n,12):
                self.check()
                candidate,count=descend_piece(candidate,order,visit[start:start+12],alternatives,dt,active,
                                                j.st,j.predecessors,j.idle,j.deadline)
                self.local_calls+=count
        return encode_decisions(candidate,order,code,m)

    def pulse(self,g,setting,use_tae):
        j=self.job
        indices=np.argsort(g.scores[:,0],kind="stable")
        how=setting["parents"]
        parents=[g.genes[indices[0]].copy()]
        parents.extend(g.genes[idx].copy() for idx in self.rng.choice(indices[1:16],how-1,replace=False))
        bank=(self.codes(parents) if use_tae else [dict(zip(("machine","order"),phenotype(j,x)[:2])) for x in parents])

        slots=indices[-how:]
        for i,base in enumerate(parents):
            self.check()
            item=bank[i]; mate=bank[(i+1)%how]
            if use_tae:
                pred=self.rankings(item,mate,"seq",j.n)
                preferred=self.rankings(item,mate,"aco",j.m)
            else:
                pred=mate["order"]
                preferred=np.column_stack((mate["machine"],item["machine"],self.rng.randint(j.m,size=j.n)))
            gene=self.propose(base,item,mate,pred,preferred,setting,i)
            evaluated=self.assess(gene[None])[0]
            self.proposals+=1
            slot=slots[i]
            if evaluated[0]<g.scores[slot,0]:
                g.genes[slot]=g.witness[slot]=gene
                g.scores[slot]=evaluated
                self.accepted+=1
        return g

    def run_version(self,setting):
        j=self.job
        self.start=perf_counter(); self.end=self.start+self.seconds
        initial=self.rng.rand(3*j.n,40).T.copy()
        initial_hash=hashlib.sha256(initial.tobytes()).hexdigest()
        g=Group(initial,self.assess(initial),initial.copy())
        self.consider(g,perf_counter()-self.start)
        self.graph_rank=self.ranks()
        previous=g.scores[:,0].copy(); stall=0; since=0
        try:
            while True:
                self.check()
                fit=g.scores[:,0]
                gain=previous.min()-fit.min()
                if gain < -1e-7:
                    raise RuntimeError("Elitist fitness worsened with a mismatched population")
                stall=stall+1 if gain<=1e-12 else 0
                change=np.sqrt(40*max(0.,gain))/max(1.,1.+np.sum(previous-fit))
                if self.policy=="actor":
                    p=self.actor.probabilities((fit.std(ddof=1)/1000,self.prior/fit.mean(),self.prior/fit.min(),change))
                    action=int(self.rng.choice(20,p=p))+1
                elif self.policy=="uniform":
                    action=1+int(self.rng.randint(20))
                else:
                    action=1
                self.actions[action]+=1
                previous=fit.copy()
                since+=1

                if stall==20:
                    self.rng.rand()
                nxt=regular(self,g,action)
                if self.variant!="off" and (self.generations==0 or
                   (since>=setting["gap"] and (stall>=5 or since>=3*setting["gap"]))):
                    self.triggers+=1
                    nxt=self.pulse(nxt,setting,self.variant!="direct")
                    since=0
                stamp=perf_counter()
                if stamp>=self.end:
                    raise TimedOut
                g=nxt
                self.generations+=1
                self.completed_triggers=self.triggers
                self.consider(g,stamp-self.start)
        except TimedOut:
            pass
        elapsed=perf_counter()-self.start
        def result(best):
            if best is None:
                return None
            scores,witness,stamp=best
            _,_,f,e,t=phenotype(j,witness)
            np.testing.assert_allclose(scores,[f,e,t],rtol=1e-11,atol=1e-8)
            assert stamp<self.seconds
            return dict(fitness=f,energy=e,makespan=t,feasible=bool(t<=j.deadline),gene=witness.tolist(),accepted_s=stamp)
        return dict(initial_hash=initial_hash,budget=self.seconds,elapsed=elapsed,generations=self.generations,
                    triggers=self.triggers,completed_triggers=self.completed_triggers,proposals=self.proposals,
                    accepted=self.accepted,z_consumed=self.z_uses,outer_evaluations=self.calls,local_evaluations=self.local_calls,
                    best_fitness=result(self.best_fitness),best_feasible=result(self.best_feasible),actions=self.actions)
