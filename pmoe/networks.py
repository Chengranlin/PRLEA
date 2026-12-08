import itertools
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .domain import encode


class TAE(nn.Module):
    def __init__(self, max_tasks, max_machines, width=64, encoder_type="transformer"):
        super().__init__()
        self.dmax = math.ceil(.40*max_tasks)
        self.processors = max_machines
        self.context = nn.Linear(9, width)
        self.input = nn.Linear(3, width)
        self.position = nn.Parameter(torch.randn(max_tasks, width)*.02)
        self.encoder_type = encoder_type
        if encoder_type == "transformer":
            block = nn.TransformerEncoderLayer(width, 4, width*2, dropout=0, batch_first=True)
            self.encoder = nn.TransformerEncoder(block, 2, enable_nested_tensor=False)
        elif encoder_type in ("lstm","bilstm"):
            bi = encoder_type == "bilstm"
            self.encoder = nn.LSTM(width, width//2 if bi else width, batch_first=True,
                                   bidirectional=bi)
        else:
            raise ValueError(f"Invalid encoder {encoder_type}")
        self.pool = nn.Linear(width, 4)
        self.project = nn.Linear(width*4, self.dmax)
        self.unproject = nn.Linear(self.dmax, width)
        self.lstm = nn.LSTM(width, width, batch_first=True)
        self.machines = nn.Linear(width, max_machines)
        self.machine_cost = nn.Sequential(nn.Linear(4,16),nn.SiLU(),nn.Linear(16,1))
        self.freq = nn.Linear(width, 1)
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)

    def encode(self, context, gene, length):
        pos = self.position[:context.size(1)]
        valid = torch.arange(len(pos), device=context.device)[None] < length[:, None]
        features = self.context(context) + self.input(gene) + pos
        if self.encoder_type == "transformer":
            x = self.encoder(features, src_key_padding_mask=~valid)
        else:
            packed = nn.utils.rnn.pack_padded_sequence(features,length.cpu(),batch_first=True,
                                                       enforce_sorted=False)
            x,_ = self.encoder(packed)
            x,_ = nn.utils.rnn.pad_packed_sequence(x,batch_first=True,total_length=len(pos))
        weights = self.pool(x).masked_fill(~valid[..., None], -torch.inf).softmax(dim=1)
        z = self.project(torch.bmm(weights.transpose(1,2), x).flatten(1)).tanh()
        dims = (2*length+4)//5
        return z * (torch.arange(self.dmax, device=z.device) < dims[:, None])

    def decode(self, ctx, z, costs):
        pos = self.position[:ctx.size(1)]
        task = self.context(ctx) + pos
        states, _ = self.lstm(task + self.unproject(z)[:, None])
        order = self.query(states) @ self.key(task).transpose(1,2) / math.sqrt(states.size(-1))
        direct = self.machine_cost(costs).squeeze(-1)
        return self.machines(states)+direct-2*costs[...,0], order, self.freq(states).squeeze(-1).sigmoid()


def machine_features(job, max_machines):
    data = np.zeros((job.n,max_machines,4),np.float32)
    data[:,:job.m,0] = np.log(job.time/job.time.min(1,keepdims=True))
    data[:,:job.m,1] = job.low
    data[:,:job.m,2] = job.offset
    data[:,:job.m,3] = job.cubic
    return data


def batch_of(items, device, max_machines):
    width = max(job.n for job, _ in items)
    b = len(items)
    context, genes = np.zeros((b,width,9), np.float32), np.zeros((b,width,3), np.float32)
    target_m, target_o = np.zeros((b,width), np.int64), np.zeros((b,width), np.int64)
    order_valid = np.ones((b,width,width), dtype=bool)
    costs = np.zeros((b,width,max_machines,4),np.float32)
    ns, ms = [], []
    for i, (job, x) in enumerate(items):
        n = job.n
        ns.append(n)
        ms.append(job.m)
        context[i,:n] = job.features
        costs[i,:n] = machine_features(job,max_machines)
        genes[i,:n] = x.reshape(3,n).T
        target_m[i,:n] = np.minimum((x[:n]*job.m).astype(int),job.m-1)
        order = np.argsort(-x[n:2*n],kind="stable")
        target_o[i,:n] = order
        rank = np.argsort(order)
        pred = np.array([max((rank[p]+1 for p in row), default=0) for row in job.incoming])
        step = np.arange(n)[:,None]
        order_valid[i,:n] = False
        order_valid[i,:n,:n] = (step >= pred) & (step <= rank)
    return [torch.as_tensor(x, device=device) for x in
            (context,genes,ns,ms,target_m,target_o,order_valid,costs)]


def tae_loss(model, batch):
    context, input_, ns, ms, target_m, target_o, order_valid, costs = batch
    z = model.encode(context, input_, ns)
    machine, order, freq = model.decode(context,z,costs)
    valid = torch.arange(input_.shape[1],device=ns.device)[None] < ns[:,None]
    machine = machine.masked_fill(torch.arange(model.processors,device=ns.device) >= ms[:,None,None],
                                  -torch.inf)[valid]
    order = order.masked_fill(~order_valid,-torch.inf)[valid]
    true_m, true_o = target_m[valid], target_o[valid]
    f, true_f = freq[valid], input_[:,:,2][valid]
    loss = F.cross_entropy(machine,true_m)+F.cross_entropy(order,true_o)+F.mse_loss(f,true_f)
    return loss, ((machine.argmax(-1)==true_m).float().mean(),
                  (order.argmax(-1)==true_o).float().mean(), (f-true_f).abs().mean())


@torch.inference_mode()
def latent_vectors(model, job, population, device):
    b = len(population)
    context = torch.as_tensor(job.features,device=device).expand(b,-1,-1)
    inputs = torch.as_tensor(np.asarray(population).reshape(b,3,job.n).transpose(0,2,1),
                             device=device,dtype=torch.float32)
    n = torch.full((b,),job.n,device=device)
    z = model.encode(context,inputs,n)
    return (.5+.5*z[:,:math.ceil(.40*job.n)].cpu().numpy()).astype(np.float32)


def roulette(logits, quantile):
    p = np.exp(logits - logits.max())
    cdf = p.cumsum()
    return min(len(cdf)-1, int(np.searchsorted(cdf,quantile*cdf[-1],side="right")))


def decode_decisions(job, machine, order, frequency, uniforms, safe=True):
    from .domain import score
    groups = [slice(i,min(i+4,job.m)) for i in range(0,job.m,4)]
    machine = machine[:,:job.m]
    indeg = job.degree.copy()
    selected = np.zeros(job.n,dtype=bool)
    seq=[]
    for logits in order:
        eligible = (indeg == 0) & ~selected
        if not eligible.any():
            raise RuntimeError("Masked decoder has no ready task")
        i = np.where(eligible,logits,-np.inf).argmax().item()
        seq.append(i)
        selected[i] = True
        for successor in job.successors[i]:
            indeg[successor] -= 1
    allocation = np.empty(job.n,dtype=np.intp)
    free = np.zeros(job.m)
    finish = np.zeros(job.n)
    ids = np.arange(job.m,dtype=np.intp)
    for t in seq:
        arr = free.copy()
        for predecessor, delay in job.precedence[t]:
            arr = np.maximum(arr,finish[predecessor] + delay*(ids!=allocation[predecessor]))
        eft = arr+job.time[t]
        eps = .10*job.time[t].min()
        logits = machine[t]-(eft-eft.min())/max(eps,1e-6) if safe else machine[t]
        mass = np.stack([np.logaddexp.reduce(logits[g]) for g in groups])
        g = groups[roulette(mass,uniforms[t,0])]
        k = g.start+roulette(logits[g],uniforms[t,1])
        allocation[t] = k
        free[k] = finish[t] = eft[k]


    chromosome = encode(allocation,np.asarray(seq,dtype=np.intp),frequency,job.m)
    if safe:
        learned = score(job,allocation,chromosome[job.n:2*job.n],frequency)
        if not learned["feasible"]:
            chromosome[-job.n:] = 1
            if finish.max() <= job.deadline:
                for toward in (.5,.75,.875):
                    f = frequency+(1-frequency)*toward
                    if score(job,allocation,chromosome[job.n:2*job.n],f)["feasible"]:
                        chromosome[-job.n:] = f
                        break
    return chromosome


@torch.inference_mode()
def latent_decode(model, job, vector, device, uniforms, safe=True):
    ctx = torch.as_tensor(job.features,device=device)[None]
    z = torch.zeros((1,model.dmax),device=device)
    z[0,:len(vector)] = torch.as_tensor(vector*2-1,device=device)
    costs = torch.as_tensor(machine_features(job,model.processors),device=device)[None]
    machine, order, frequency = [o[0].cpu().numpy() for o in model.decode(ctx,z,costs)]
    return decode_decisions(job,machine,order,frequency,uniforms,safe=safe)


class PMoE(nn.Module):
    fractions = (.20,.35,.50)

    def __init__(self, experts=5, top_k=2, width=64, temperature=.35):
        super().__init__()
        self.top_k = min(top_k,experts)
        self.temp = temperature
        self.encoder = nn.Sequential(nn.Linear(9,width),nn.Tanh())
        self.gate = nn.Linear(width,experts)
        self.experts = nn.ModuleList(nn.Sequential(nn.Linear(width,width),nn.Tanh(),
                                                   nn.Linear(width,23)) for _ in range(experts))
        self.value = nn.Sequential(nn.Linear(width,width),nn.Tanh(),nn.Linear(width,1))

    def threshold(self, x):

        def soft_sum(j):
            if not j:
                return torch.zeros_like(x[..., :1])
            sets = list(itertools.combinations(range(x.shape[-1]),j))
            return .12*torch.logsumexp(x[..., sets].sum(-1)/.12,dim=-1,keepdim=True)
        return soft_sum(self.top_k)-soft_sum(self.top_k-1)

    def forward(self, states):
        x = self.encoder(states)
        logits = self.gate(x)
        if self.training and len(self.experts)>1:
            logits = logits + torch.randn_like(logits)*F.softplus(logits)
        alpha = (logits + F.logsigmoid((logits-self.threshold(logits))/self.temp)).softmax(-1)
        expert = torch.stack([net(x) for net in self.experts],dim=-2)
        share, original, latent = [v.softmax(-1) for v in expert.split((3,10,10),dim=-1)]
        joint = (alpha[...,None,None,None] * share[...,None,None]
                 * original[...,None,:,None] * latent[...,None,None,:]).sum(-4)
        return joint.flatten(-3), self.value(x).squeeze(-1), alpha

    @staticmethod
    def action(index):
        p, index = divmod(int(index),100)
        original, latent = divmod(index,10)
        return PMoE.fractions[p], original, latent
