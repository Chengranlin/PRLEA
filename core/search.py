from collections import Counter
from time import perf_counter
import hashlib

import numpy as np
import torch

from .public_core import batch_scores, decoded_score, phenotype
from .operators import Group, cross, mutation, regular


class TimedOut(Exception):
    pass


class Actor:
    def __init__(self, layers):
        self.layers = list(layers)

    def probabilities(self,features):
        x=np.asarray(features,dtype=np.float32)
        for w,b in self.layers[:2]:
            x=np.maximum(0,w@x+b)
        w,b=self.layers[2]
        logits=(w@x+b).astype(np.float64)
        p=np.exp(logits-logits.max())
        return p/p.sum()


class Trial:
    def __init__(self,job,seed,actor,models,seconds, *, number, prior, q, smatrix):
        self.job,self.actor,self.models=job,actor,models
        self.rng=np.random.RandomState(seed)
        self.number = number
        self.prior = prior
        self.q = q
        self.smatrix = smatrix
        self.calls=self.local_calls=self.generations=self.triggers=self.completed_triggers=0
        self.declining_states=0
        self.actions=Counter()
        self.best_fitness=self.best_feasible=None
        self.seconds=seconds

    def check(self):
        if perf_counter()>=self.end:
            raise TimedOut

    def assess(self,genes):
        self.check()
        scores=batch_scores(np.asarray(genes),*self.job.arrays())
        self.calls+=len(genes)
        self.check()
        return scores

    def discrete(self,x):
        self.check()
        n=self.job.n
        val=decoded_score(x[:n].astype(np.int64)-1,x[n:2*n],x[2*n:],*self.job.arrays())[0]
        self.local_calls+=1
        self.check()
        return val

    def consider(self,g,elapsed):
        def keep(idx):
            return (g.scores[idx].copy(),g.witness[idx].copy(),elapsed)
        k=int(np.argmin(g.scores[:,0]))
        if self.best_fitness is None or g.scores[k,0]<self.best_fitness[0][0]:
            self.best_fitness=keep(k)
        ids=np.flatnonzero(g.scores[:,2]<=self.job.deadline)
        if len(ids):
            k=ids[g.scores[ids,1].argmin()]
            if self.best_feasible is None or g.scores[k,1]<self.best_feasible[0][1]:
                self.best_feasible=keep(k)

    def matching_probability(self):
        u=1-self.rng.rand()
        return (u*.1+.35 if self.number<4 else u*.1+.25 if self.number<8
                else u*.1+.15 if self.number<10 else u*.05)

    def local_swap(self,sol,start):
        n=self.job.n
        best=self.discrete(sol)
        rate=self.matching_probability()
        for i in range(n-1):
            if self.rng.rand()<rate:
                for j in range(i+1,n):
                    tmp=sol.copy()
                    tmp[start+i],tmp[start+j]=sol[start+j],sol[start+i]
                    fit=self.discrete(tmp)
                    if fit<best:
                        sol,best=tmp,fit
        return sol

    def insert_and_mutate_machines(self,sol):
        n=self.job.n
        temp=sol.copy(); best=self.discrete(sol)
        rate=self.matching_probability()
        for i in range(n-1):
            if self.rng.rand()<rate:
                for j in range(i+1,n):
                    temp[j]=sol[i]
                    temp[i:j]=sol[i+1:j+1]
                    fit=self.discrete(temp)
                    if fit<best:
                        sol,best=temp.copy(),fit
        temp=sol.copy(); best=self.discrete(sol)
        for i in range(n-1):
            temp[i]=self.rng.randint(1,self.job.m+1)
            fit=self.discrete(temp)
            if fit<best:
                sol,best=temp.copy(),fit
        return sol

    def insert_sequence(self,sol):
        n=self.job.n
        for _ in range(5):
            tmp=sol.copy(); before=self.discrete(sol)
            i,j=self.rng.permutation(n)[:2]
            tmp[n+j]=sol[n+i]
            if i<j:
                tmp[n+i:n+j]=sol[n+i+1:n+j+1]
            if self.discrete(tmp)<before:
                sol=tmp
        return sol

    def latent_group(self,g,kind):
        self.check()
        n,m=self.job.n,self.job.m
        pop=g.genes.copy()
        model=self.models[kind]
        if kind=="seq":
            tokens=np.argsort(pop[:,n:2*n],axis=1,kind="stable")+1
        else:
            pop[:,:n]=np.ceil(pop[:,:n]*m)

            tokens=np.tile(pop.ravel(order="F")[:n].astype(np.int64),(len(pop),1))
        encoded=[]
        for row in tokens:
            self.check()
            encoded.append(model.reduce(row))
        z=np.stack([pair[0].numpy()[0] for pair in encoded])
        width=z.shape[1]
        mixed=np.c_[pop[:,:n],z,pop[:,2*n:]] if kind=="seq" else np.c_[z,pop[:,n:]]
        mixed=mutation(cross(mixed,g.scores[:,0],self.rng),self.rng)
        offspring=[]
        for i,(saved_z,decoder_input) in enumerate(encoded):
            self.check()

            predicted=model.rise(saved_z,decoder_input).copy()
            if kind=="seq":
                sol=np.r_[np.ceil(mixed[i,:n]*m),predicted,mixed[i,n+width:]]
                sol=self.local_swap(sol,0)
                sol=self.insert_and_mutate_machines(sol)
            else:
                for j in np.flatnonzero((predicted<1)|(predicted>m)):
                    predicted[j]=self.rng.randint(1,m+1)
                tail=mixed[i,width:]
                sol=np.r_[predicted,np.argsort(tail[:n],kind="stable")+1,tail[n:]]
                sol=self.local_swap(sol,n)
                sol=self.insert_sequence(sol)
            uniforms=self.rng.random_sample((n,2))
            sol[:n]=(sol[:n]-uniforms[:,0])/m
            sol[n:2*n]=(sol[n:2*n]-uniforms[:,1])/n
            offspring.append(sol)
        offspring=np.stack(offspring)
        scores=self.assess(offspring)


        improved=scores[:,0]<g.scores[:,0]
        g.scores[improved]=scores[improved]
        g.witness[improved]=offspring[improved]
        g.genes=offspring
        return g

    def run(self,switch):
        self.start=perf_counter(); self.end=self.start+self.seconds
        g0=self.rng.rand(3*self.job.n,40).T.copy()
        initial_hash=hashlib.sha256(g0.tobytes()).hexdigest()
        g=Group(g0,self.assess(g0),g0.copy())
        self.consider(g,perf_counter()-self.start)
        prev=g.scores[:,0].copy()
        stop=0

        try:
            while True:
                self.check()
                fit=g.scores[:,0]
                diff=prev.min()-fit.min()
                stop=stop+1 if diff==0 else 0
                if diff<0:
                    self.declining_states+=1
                change=np.sqrt(40*max(0.,diff))/(np.sum(prev-fit)+1.)
                p=self.actor.probabilities((fit.std(ddof=1)/1000,self.prior/fit.mean(),self.prior/fit.min(),change))
                action=int(self.rng.choice(20,p=p))+1
                self.actions[action]+=1
                prev=fit.copy()

                trigger=((stop==20 and self.rng.rand()<.5) or self.generations==0) and switch
                if trigger:
                    self.triggers+=1
                    count=20 if self.number<4 else 10 if self.number<8 else 6 if self.number<10 else 4
                    cut=40-count; middle=cut+(count+1)//2
                    seq=self.latent_group(g.part(slice(middle,None)),"seq")
                    aco=self.latent_group(g.part(slice(cut,middle)),"aco")
                    hd=regular(self,g.part(slice(None,cut)),action)
                    nxt=Group.join(hd,aco,seq)
                    stop=0
                else:
                    nxt=regular(self,g,action)
                stamp=perf_counter()
                if stamp >= self.end:
                    raise TimedOut
                g=nxt
                self.generations+=1
                self.completed_triggers+=int(trigger)
                self.consider(g,stamp-self.start)
        except TimedOut:
            pass
        elapsed=perf_counter()-self.start
        def serial(best):
            if best is None:
                return None
            rec,x,stamp=best
            _,_,f,e,t=phenotype(self.job,x)
            np.testing.assert_allclose([f,e,t],rec,rtol=1e-11,atol=1e-8)
            assert stamp<=self.seconds
            return dict(fitness=f,energy=e,makespan=t,feasible=bool(t<=self.job.deadline),gene=x.tolist(),accepted_s=stamp)
        return dict(switch=int(switch),initial_hash=initial_hash,elapsed=elapsed,budget=self.seconds,
                    generations=self.generations,switch_attempts=self.triggers,switch_completed=self.completed_triggers,
                    declined_states=self.declining_states,outer_evaluations=self.calls,local_evaluations=self.local_calls,
                    action_hist=self.actions,best_fitness=serial(self.best_fitness),best_feasible=serial(self.best_feasible))
