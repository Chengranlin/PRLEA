import numpy as np
import torch
from torch import nn
from .networks import PMoE

def policy_episode(actor, trial, steps, dual, train, device, gamma):
    logs, values, weights, rewards = [],[],[],[]
    for t in range(steps):
        x = torch.as_tensor(trial.state(t/steps),device=device)[None]
        p,v,alpha = actor(x)
        law = torch.distributions.Categorical(probs=p)

        if train:
            a = law.sample()
        else:
            q = p[0].cpu().numpy().astype(np.float64)
            a = torch.tensor([trial.policy_rng.choice(len(q),p=q/q.sum())],device=device)
        rewards.append(trial.step(PMoE.action(a.item()),dual))
        logs.append(law.log_prob(a).squeeze())
        values.append(v.squeeze())
        weights.append(alpha.squeeze(0))
    returns = []
    running = 0.
    for r in reversed(rewards):
        running = r + gamma*running
        returns.append(running)
    return (torch.stack(logs),torch.stack(values),torch.stack(weights),
            torch.tensor(returns[::-1],device=device,dtype=torch.float32), float(np.sum(rewards)))


def update_policy(actor, optimizer, logs, v, alpha, returns, load_balance):
    p=alpha.mean(0)
    entropy=-(p*p.clamp_min(1e-12).log()).sum()
    loss=-(logs*(returns-v.detach())).mean()+.5*(v-returns).square().mean()
    loss-=load_balance*entropy
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite policy loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(actor.parameters(),1.)
    optimizer.step()
    return loss.detach()
