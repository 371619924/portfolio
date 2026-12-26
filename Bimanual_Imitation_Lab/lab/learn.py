"""Training and evaluation. Everything that defines a run is in its settings, so a run can be repeated and compared."""
import time

import numpy as np
import torch

from .policies import KINDS
from .world import STEPS, World

REPLAN = 10                                                         # new plan every 0.2 seconds


class Scale:
    def __init__(self, demos):
        o, a = np.concatenate([d["seen"] for d in demos]), np.concatenate([d["done"] for d in demos])
        self.om, self.os, self.am, self.as_ = (torch.tensor(v) for v in (o.mean(0), o.std(0) + 1e-2, a.mean(0), a.std(0) + 1e-2))


def batches(demos, piece, scale):
    """All demonstrations as tensors. Beyond the end of a demonstration the last command is repeated and marked as not real."""
    see = torch.stack([(torch.tensor(d["seen"]) - scale.om) / scale.os for d in demos])
    act = torch.stack([(torch.tensor(d["done"]) - scale.am) / scale.as_ for d in demos])
    T = see.shape[1]
    return see, torch.cat([act, act[:, -1:].expand(-1, piece, -1)], 1), T


def train(demos, kind, steps=3000, seed=0, batch=64, rate=5e-4):
    torch.manual_seed(seed)
    scale, net = Scale(demos), KINDS[kind]()
    see, act, T = batches(demos, net.piece, scale)
    opt = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, rate, steps, pct_start=.05)
    avg = {k: v.clone() for k, v in net.state_dict().items()}
    offs = torch.arange(net.piece)
    for i in range(steps):
        d, t = torch.randint(len(demos), (batch,)), torch.randint(T, (batch,))
        idx = t[:, None] + offs
        loss = net.loss(see[d, t], act[d[:, None], idx], (idx < T).float())
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); plan.step()
        k = min(.995, (i + 1) / (i + 10))
        for n, v in net.state_dict().items():                       # averaged weights: less dependence on the last few batches
            avg[n].lerp_(v, 1 - k) if v.is_floating_point() else avg[n].copy_(v)
    net.load_state_dict(avg)
    return net.eval(), scale, float(loss.detach())


@torch.no_grad()
def evaluate(net, scale, seeds, world=None):
    """Runs the policy from new cube positions. Returns the furthest stage of each attempt."""
    world, out = world or World(), []
    for s in seeds:
        torch.manual_seed(s)
        see, plan = world.reset(s), None
        for t in range(STEPS):
            j = t % REPLAN if net.piece > 1 else 0
            if j == 0:
                x = net.act(((torch.tensor(see) - scale.om) / scale.os)[None])[0]
                plan = (x * scale.as_ + scale.am).numpy()
            see = world.step(plan[j])
            if world.best == 4:
                break
        out.append(world.best)
    return out


def interval(k, n, z=1.96):
    """Wilson interval for a success rate."""
    p = k / n; m = (p + z * z / 2 / n) / (1 + z * z / n); h = z / (1 + z * z / n) * (p * (1 - p) / n + z * z / 4 / n / n) ** .5
    return round(m - h, 3), round(m + h, 3)
