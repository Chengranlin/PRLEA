import numpy as np
from core.public_core import njit


@njit(cache=True)
def topological(prior,parents):
    n=len(prior)
    scan=np.argsort(prior,kind="mergesort")
    done=np.zeros(n,np.bool_)
    result=np.empty(n,np.int64)
    filled=0
    while filled<n:
        before=filled
        for t in scan:
            if done[t]:
                continue
            ready=True
            for p in parents[t]:
                if p>=0 and not done[p]:
                    ready=False
                    break
            if ready:
                done[t]=True
                result[filled]=t
                filled+=1
        if before==filled:
            raise ValueError("cycle")
    return result


@njit(cache=True)
def processing_tables(code,ct,low,offset,cubic):
    n,m=ct.shape
    dt=np.empty_like(ct)
    energy=np.empty_like(ct)
    for t in range(n):
        for k in range(m):
            f=low[k]+(1-low[k])*code[t]
            dt[t,k]=ct[t,k]/f
            energy[t,k]=dt[t,k]*(offset[k]+cubic[k]*f**3)
    return dt,energy


@njit(cache=True)
def fixed_score(order,machine,dt,active,st,pred,idle,deadline):
    n,m=dt.shape
    available=np.zeros(m)
    finish=np.empty(n)
    used=0.
    span=0.
    for t in order:
        k=machine[t]
        ready=available[k]
        for p in pred[t]:
            if p<0:
                break
            ready=max(ready,finish[p]+(st[p,t] if machine[p]!=k else 0.))
        finish[t]=ready+dt[t,k]
        available[k]=finish[t]
        span=max(span,finish[t])
        used+=active[t,k]
    energy=used+idle.sum()*span
    return energy+(2*n+(span-deadline)*m*.5 if span>deadline else 0.),energy,span


@njit(cache=True)
def construct(order,old,preferred,dt,active,st,pred,idle,weight,preference):
    n,m=dt.shape
    machine=np.empty(n,np.int64)
    free=np.zeros(m)
    finish=np.empty(n)
    span=0.
    idle_rate=idle.sum()
    for t in order:
        best=np.inf
        selected=0
        endtime=0.
        unit=active[t].mean()
        duration_unit=max(1.,dt[t].mean())
        for k in range(m):
            start=free[k]
            for p in pred[t]:
                if p<0:
                    break
                start=max(start,finish[p]+(st[p,t] if machine[p]!=k else 0.))
            end=start+dt[t,k]
            obj=active[t,k]+weight*unit*end/duration_unit+idle_rate*max(0.,end-span)
            if k==preferred[t,0]:
                obj-=preference*unit
            if k==old[t]:
                obj-=.035*unit
            if obj<best:
                best,selected,endtime=obj,k,end
        machine[t]=selected
        free[selected]=finish[t]=endtime
        span=max(span,endtime)
    return machine


@njit(cache=True)
def descend_piece(machine,order,visit,choices,dt,active,st,pred,idle,deadline):
    result=machine.copy()
    score=fixed_score(order,result,dt,active,st,pred,idle,deadline)[0]
    number=1
    for t in visit:
        original=result[t]
        best=original
        for j in range(choices.shape[1]):
            k=choices[t,j]
            if k==original:
                continue
            already=False
            for h in range(j):
                if choices[t,h]==k:
                    already=True
                    break
            if already:
                continue
            result[t]=k
            value=fixed_score(order,result,dt,active,st,pred,idle,deadline)[0]
            number+=1
            if value<score-1e-12:
                best=k
                score=value
        result[t]=best
    return result,number
