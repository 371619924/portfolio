"""Three ways to learn from demonstrations. Each one sees the current state and is trained to repeat the teacher's commands.
- step: a plain network that predicts the next command only
- act: a transformer that predicts a whole piece of motion at once, with a latent variable for style (Zhao et al. 2023)
- diffusion: starts from noise and refines a piece of motion step by step (Chi et al. 2023)"""
import math

import torch
from torch import nn

from .world import ACT, OBS

PIECE, PER = 40, 4                                                  # commands predicted at once (0.8 seconds), and commands in one token: fewer tokens train four times faster
TOKENS = PIECE // PER


class Step(nn.Module):
    piece = 1

    def __init__(self, width=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(OBS, width), nn.GELU(), nn.Linear(width, width), nn.GELU(), nn.Linear(width, width), nn.GELU(), nn.Linear(width, ACT))

    def loss(self, see, act, real):
        return ((self.net(see)[:, None] - act).abs().mean(-1) * real).sum() / real.sum()

    def act(self, see):
        return self.net(see)[:, None]


def layer(width):
    return dict(d_model=width, nhead=4, dim_feedforward=3 * width, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)


class Act(nn.Module):
    piece, latent = PIECE, 16

    def __init__(self, width=96, kl=1.0):
        super().__init__()
        self.kl = kl
        self.see1, self.see2, self.a_in = nn.Linear(OBS, width), nn.Linear(OBS, width), nn.Linear(ACT * PER, width)
        self.cls, self.when = nn.Parameter(torch.zeros(1, 1, width)), nn.Parameter(torch.randn(1, TOKENS, width) * .02)
        self.style = nn.TransformerEncoder(nn.TransformerEncoderLayer(**layer(width)), 1, enable_nested_tensor=False)
        self.stats, self.z_in = nn.Linear(width, 2 * self.latent), nn.Linear(self.latent, width)
        self.dec, self.out = nn.TransformerDecoder(nn.TransformerDecoderLayer(**layer(width)), 3, norm=nn.LayerNorm(width)), nn.Linear(width, ACT * PER)

    def decode(self, see, z):
        return self.out(self.dec(self.when.expand(len(see), -1, -1), torch.stack([self.see2(see), self.z_in(z)], 1))).view(-1, PIECE, ACT)

    def loss(self, see, act, real):
        x = torch.cat([self.cls.expand(len(see), -1, -1), self.see1(see)[:, None], self.a_in(act.reshape(-1, TOKENS, ACT * PER)) + self.when], 1)
        hide = torch.cat([torch.zeros(len(see), 2, dtype=torch.bool), real[:, ::PER] == 0], 1)
        mean, logv = self.stats(self.style(x, src_key_padding_mask=hide)[:, 0]).chunk(2, -1)
        guess = self.decode(see, mean + torch.randn_like(mean) * (logv / 2).exp())
        kl = (-.5 * (1 + logv - mean ** 2 - logv.exp())).sum(-1).mean()
        return ((guess - act).abs().mean(-1) * real).sum() / real.sum() + self.kl * kl

    def act(self, see):
        return self.decode(see, torch.zeros(len(see), self.latent))


class Diffusion(nn.Module):
    piece, train_steps, use_steps = PIECE, 100, 10

    def __init__(self, width=96):
        super().__init__()
        self.a_in, self.see, self.time = nn.Linear(ACT * PER, width), nn.Linear(OBS, width), nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        self.when = nn.Parameter(torch.randn(1, TOKENS, width) * .02)
        self.net, self.out = nn.TransformerDecoder(nn.TransformerDecoderLayer(**layer(width)), 3, norm=nn.LayerNorm(width)), nn.Linear(width, ACT * PER)
        t = torch.arange(self.train_steps + 1) / self.train_steps
        c = torch.cos((t + .008) / 1.008 * math.pi / 2) ** 2
        self.register_buffer("keep", (c / c[0])[1:].clamp(1e-4, 1))    # how much of the motion is left at each noise level
        self.register_buffer("freq", torch.exp(torch.arange(width // 2) * -math.log(1000) / (width // 2 - 1)))

    def clean(self, noisy, t, see):
        w = t[:, None].float() * self.freq
        mem = torch.stack([self.see(see), self.time(torch.cat([w.sin(), w.cos()], -1))], 1)
        return self.out(self.net(self.a_in(noisy.reshape(-1, TOKENS, ACT * PER)) + self.when, mem)).view(-1, PIECE, ACT)    # predicts the clean motion

    def loss(self, see, act, real):
        t = torch.randint(0, self.train_steps, (len(see),)); k = self.keep[t][:, None, None]
        noisy = k.sqrt() * act + (1 - k).sqrt() * torch.randn_like(act)
        return (((self.clean(noisy, t, see) - act) ** 2).mean(-1) * real).sum() / real.sum()

    def act(self, see):
        x, ts = torch.randn(len(see), PIECE, ACT), torch.linspace(self.train_steps - 1, 0, self.use_steps).round().long()
        for i, t in enumerate(ts):
            k = self.keep[t]; a = self.clean(x, t.expand(len(see)), see).clamp(-4, 4)
            if i + 1 == len(ts):
                return a
            noise, k2 = (x - k.sqrt() * a) / (1 - k).sqrt(), self.keep[ts[i + 1]]
            x = k2.sqrt() * a + (1 - k2).sqrt() * noise              # DDIM: 10 large steps in place of 100 small ones


KINDS = {"step": Step, "act": Act, "diffusion": Diffusion}
