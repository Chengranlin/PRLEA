from dataclasses import dataclass
import numpy as np


def mround(x):
    return int(np.floor(x+.5))


@dataclass
class Group:
    genes: np.ndarray
    scores: np.ndarray
    witness: np.ndarray

    def part(self,rows):
        return Group(self.genes[rows].copy(),self.scores[rows].copy(),self.witness[rows].copy())

    def replace(self,proposals,values):
        mask=values[:,0]<self.scores[:,0]
        self.genes[mask]=proposals[mask]
        self.scores[mask]=values[mask]
        self.witness[mask]=proposals[mask]

    @classmethod
    def join(cls,*parts):
        return cls(*(np.concatenate([getattr(p,k) for p in parts]) for k in ("genes","scores","witness")))


def cross(pop,fit,rng,points=1,multiplier=.5,seq_only=False):
    ps,length=pop.shape
    output=pop.copy()
    prob=1/fit
    cdf=np.cumsum(prob/prob.sum())
    ncr=mround(ps*.9)
    for _ in range(int(np.ceil(ncr*multiplier))):
        if seq_only:
            a,b=rng.randint(ps,size=2)
            if a==11:
                b=a-1
        else:
            a,b=np.minimum(ps-1,np.searchsorted(cdf,rng.random_sample(2)))
        if points==1:
            j=rng.randint(1,length+1)
            output[a]=np.r_[pop[a,:j],pop[b,j:]]
            output[b]=np.r_[pop[b,:j],pop[a,j:]]
        elif points==2:
            j=rng.randint(1,length)
            k=rng.randint(j,length+1)
            output[a]=np.r_[pop[a,:j],pop[b,j:k],pop[a,k:]]
            output[b]=np.r_[pop[b,:j],pop[a,j:k],pop[b,k:]]
        else:
            lo,hi=(length//3+1,2*length//3) if seq_only else (1,length)
            j=rng.randint(lo,hi-1); k=rng.randint(j+1,hi); m=rng.randint(k+1,hi+1)
            output[a]=np.r_[pop[a,:j],pop[b,j:k],pop[a,k:m],pop[b,m:]]
            output[b]=np.r_[pop[b,:j],pop[a,j:k],pop[b,k:m],pop[a,m:]]
    return output


def mutation(pop,rng,multiplier=.5,segment=None):
    ps,d=pop.shape
    out=pop.copy()
    for _ in range(int(np.ceil(mround(ps*.2)*multiplier))):
        i=rng.randint(ps)
        if segment is None:
            j=rng.randint(d-1); k=rng.randint(j+1,d)
        else:
            lo,hi=segment*d//3,(segment+1)*d//3
            first=rng.randint(lo,hi-2); j=rng.randint(first+1,hi-1); k=rng.randint(j+1,hi)
        out[i,[j,k]]=rng.random_sample(2)
    return out


def adjacent(pop,rng):
    out=pop.copy()
    ps,d=pop.shape
    for _ in range((mround(ps*.9)+1)//2):
        i=rng.randint(ps); j=rng.randint(d//3,2*d//3-1)
        out[i,[j,j+1]]=out[i,[j+1,j]]
    return out


def bounds(x,best,rng):
    out=x.copy()
    for mask in ("lower","upper"):
        bad=out<=0 if mask=="lower" else out>=1
        if rng.rand()<.01:
            out[bad]=best[bad]
        else:
            out[bad]=rng.rand()
    return out


def grey_wolf(pop,fit,rng,two=False,factor=1):
    x=pop.copy(); ps,d=x.shape
    leaders=x[np.argsort(fit,kind="stable")[:3]].copy()
    for i in range(mround(ps/3)):
        delta=factor*rng.rand(3,1)*leaders-x[i]
        x[i]=(leaders-(rng.rand(3,1)*2-1)*delta).mean(0)
    x%=1.
    cdf=np.cumsum((1/fit)/(1/fit).sum())
    for _ in range((ps+1)//2):
        a,b=np.minimum(ps-1,np.searchsorted(cdf,rng.rand(2)))
        j=rng.randint(1,d if two else d+1)
        k=rng.randint(j,d+1) if two else d
        x[a,j:k]=x[b,j:k]
        x[b,j:k]=x[a,j:k]
    for i in range(0,ps,2):
        if rng.rand()<.4:
            x[i,rng.choice(d,2,replace=False)]=rng.rand(2)
    return x


def de(pop,rng):
    x=pop.copy(); ps,d=x.shape
    ids=np.arange(ps)
    for i in range(ps):
        a,b,c,e=rng.choice(ids[ids!=i],4,replace=False)
        u=x[e]+.001*(x[a]-x[b]+x[c]-x[e]); previous=x[i].copy()
        take=rng.rand(d)<.5
        x[i,take]=u[take]
        take=rng.rand(d)<.5; take[rng.randint(d)]=True
        x[i,take]=u[take]
        revert=((x[i]<=0)|(x[i]>=1))&(rng.rand(d)<.8)
        x[i,revert]=previous[revert]
    return x


def sa(trial,g,mmax):
    rng=trial.rng; x=g.genes.copy()
    scores=trial.assess(x)
    g=Group(x,scores,x.copy())
    best=x[scores[:,0].argmin()]
    mu=10.**(1000/mmax)
    y=2*rng.rand(x.shape[1])-1
    offset=np.expm1(np.log1p(mu)*np.abs(y))/mu*np.sign(y)
    proposal=np.stack([bounds(row+offset,best,rng) for row in x])
    g.replace(proposal,trial.assess(proposal))
    return g


def rime(trial,g,maxiter):
    rng=trial.rng; x=g.genes.copy(); scores=trial.assess(x)
    g=Group(x,scores,x.copy()); best=x[scores[:,0].argmin()]
    factor=.1*(2*rng.rand()-1)*np.cos(np.pi/(maxiter/10))*(1-mround(5/maxiter)/5)
    changes=rng.rand(*x.shape)<.1/np.sqrt(maxiter)
    proposal=np.where(changes,best+factor*rng.rand(*x.shape),x)
    rates=scores[:,0]/np.linalg.norm(scores[:,0])
    proposal=np.where(rng.rand(*x.shape)<rates[:,None],best,proposal)

    best_fit=scores[:,0].min()
    for i,row in enumerate(proposal):
        next_x=bounds(row,best,rng); rec=trial.assess(next_x[None])[0]
        if rec[0]<g.scores[i,0]:
            g.genes[i]=g.witness[i]=next_x; g.scores[i]=rec
            if rec[0]<best_fit:
                best,best_fit=next_x,rec[0]
    return g


def sparrow(trial,g):
    rng=trial.rng; x=g.genes.copy(); scores=g.scores.copy()
    ps,d=x.shape; old=g.genes; ranks=np.argsort(scores[:,0],kind="stable")
    best=old[ranks[0]]; worst=old[ranks[-1]]
    fmin,fmax=scores[ranks[0],0],scores[ranks[-1],0]; k=mround(ps*.3)
    sunny=rng.rand()<.9
    def visit(idx,proposal):
        x[idx]=bounds(proposal,best,rng)
        scores[idx]=trial.assess(x[idx:idx+1])[0]
    for r,idx in enumerate(ranks[:k],1):
        y=old[idx]*np.exp(-r/(max(rng.rand(),1e-20)*1000)) if sunny else old[idx]+rng.randn()
        visit(idx,y)
    guide=x[scores[:,0].argmin()].copy()
    for r,idx in enumerate(ranks[k:],k+1):
        a=np.floor(rng.rand(d)*2)*2-1
        if r>ps/2:
            y=rng.randn()*np.exp((worst-old[idx])/r**2)
        else:
            y=guide+(np.abs(old[idx]-guide)@a)/d
        visit(idx,y)
    for b in ranks[rng.permutation(ps)[:20]]:
        idx=ranks[b]
        if g.scores[idx,0]>fmin:
            y=best+rng.randn(d)*np.abs(old[idx]-best)
        else:
            y=old[idx]+(rng.rand()*2-1)*np.abs(old[idx]-worst)/(g.scores[idx,0]-fmax+1e-50)
        visit(idx,y)
    g.replace(x,scores)
    return g


def q_factor(trial,x,fit,history):
    best=x[fit.argmin()]
    e=np.square(x-best).sum()
    dev=fit-fit.mean()
    d=np.sqrt((np.abs(fit[:,None]-fit[None,:])*np.square(dev)[:,None]).sum())
    r_index=2
    if len(history)>3:
        a,b,c=[v.sum() for v in history[-3:]]
        r=np.divide(b-c,a-b+1.)
        r_index=0 if r<=30 else 1 if r<=1000 else 2
    state=trial.smatrix[int(e>400)+int(e>600),int(d>40000)+int(d>100000),r_index,0]
    return int(np.argmax(trial.q[int(state)-1]))+1


def regular(trial,g,action):
    rng=trial.rng
    repeats={1:5,2:8,3:5,4:8,5:2,6:2,7:2,8:5,9:8,10:2,11:2,12:8,13:8,
             14:8,15:2,16:5,17:5,18:2,19:8,20:5}
    history=[]
    for _ in range(repeats[action]):
        trial.check()
        if action in (5,10):
            g=sa(trial,g,10 if action==5 else 100)
            if action==5:
                continue
        if action in (7,15):
            g=rime(trial,g,1000 if action==7 else 10000)
            continue
        if action==18:
            g=sparrow(trial,g)
            continue
        x=g.genes; fit=g.scores[:,0]
        if action in (2,14,19,9):
            factor=1
            if action==9:
                history.append(fit.copy()); factor=q_factor(trial,x,fit,history)
            y=grey_wolf(x,fit,rng,two=action in (14,19),factor=factor)
        elif action==11:
            y=mutation(de(x,rng),rng)
            for row in y:
                row[row<=0]=rng.rand()
                row[row>=1]=rng.rand()
        elif action in (3,16):
            y=cross(x,fit,rng,2)
            if action==16:
                y=mutation(y,rng,segment=0)
            y=cross(adjacent(y,rng),fit,rng,3,seq_only=True)
            y=mutation(y,rng,segment=2 if action==16 else None)
        else:
            points=2 if action in (4,10) else 3 if action in (12,13) else 1
            cross_mult={6:2,17:1,20:2}.get(action,.5)
            mut_mult={6:3,8:3,12:1,13:1,17:2,20:1}.get(action,.5)
            y=mutation(cross(x,fit,rng,points,cross_mult),rng,mut_mult)
        g.replace(y,trial.assess(y))
    return g
