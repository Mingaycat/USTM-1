"""
Moonshot-scaled Muon + AdamW hybrid optimizer (Kimi K2/K3 style)
and WSD (Warmup-Stable-Decay) LR scheduler (DeepSeek-V4 / Kimi style).
"""
from __future__ import annotations

import math
import torch
from torch.optim import Optimizer


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step Newton-Schulz orthogonalization (bf16 when natively supported, else fp32 for T4/CPU)."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    use_bf16 = (not G.is_cuda) or (torch.cuda.get_device_capability(G.device)[0] >= 8)
    X = G.bfloat16() if use_bf16 else G.float()
    transposed = False
    if X.size(0) > X.size(1):
        X = X.T
        transposed = True
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class Muon(Optimizer):
    """Muon optimizer with Moonshot RMS-matching scale 0.2 * sqrt(max(A, B))."""

    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95, weight_decay: float = 0.01, ns_steps: int = 5):
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(g)
                buf = state["buf"]
                buf.mul_(beta).add_(g)
                # Nesterov lookahead
                g_nes = g.add(buf, alpha=beta)
                u = zeropower_via_newtonschulz5(g_nes, steps=ns_steps)
                # Moonshot RMS alignment factor so Muon LR transfers cleanly across shapes
                scale = 0.2 * math.sqrt(max(p.size(0), p.size(1)))
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(u, alpha=-lr * scale)
        return loss


class HybridMuonAdamW:
    """
    Applies:
      - Muon to 2D hidden active weight matrices
      - AdamW to embeddings, norms, biases, and gates
      - Dedicated zero-WD, higher-LR AdamW group to sparse Engram N-gram lookup tables
    """

    def __init__(
        self,
        model: torch.nn.Module,
        adam_lr: float = 3e-3,
        muon_lr: float = 2e-2,
        weight_decay: float = 0.01,
        use_muon: bool = True,
        engram_lr: float = 1e-2,
        engram_wd: float = 0.0,
    ):
        muon_params = []
        adam_decay = []
        adam_nodecay = []
        engram_params = []

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if "engram_table" in name:
                engram_params.append(p)
                continue
            is_hidden_2d = (
                use_muon
                and p.ndim == 2
                and "emb" not in name
                and p.size(0) >= 16
                and p.size(1) >= 16
            )
            if is_hidden_2d:
                muon_params.append(p)
            elif p.ndim >= 2:
                adam_decay.append(p)
            else:
                adam_nodecay.append(p)

        self.optimizers: list[Optimizer] = []
        self.base_lrs: list[float] = []

        adam_groups = []
        if adam_decay:
            adam_groups.append({"params": adam_decay, "weight_decay": weight_decay})
        if adam_nodecay:
            adam_groups.append({"params": adam_nodecay, "weight_decay": 0.0})
        if adam_groups:
            fused = torch.cuda.is_available()
            self.optimizers.append(
                torch.optim.AdamW(adam_groups, lr=adam_lr, betas=(0.9, 0.95), eps=1e-8, fused=fused)
            )
            self.base_lrs.append(adam_lr)

        if engram_params:
            fused = torch.cuda.is_available()
            self.optimizers.append(
                torch.optim.AdamW(
                    [{"params": engram_params, "weight_decay": engram_wd}],
                    lr=engram_lr, betas=(0.9, 0.95), eps=1e-8, fused=fused,
                )
            )
            self.base_lrs.append(engram_lr)

        if muon_params:
            self.optimizers.append(Muon(muon_params, lr=muon_lr, momentum=0.95, weight_decay=weight_decay))
            self.base_lrs.append(muon_lr)

        self.n_muon_params = sum(p.numel() for p in muon_params)
        self.n_adam_params = sum(p.numel() for p in adam_decay) + sum(p.numel() for p in adam_nodecay)
        self.n_engram_params = sum(p.numel() for p in engram_params)

    def zero_grad(self):
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=True)

    def set_lr_mult(self, mult: float):
        for opt, base_lr in zip(self.optimizers, self.base_lrs):
            for pg in opt.param_groups:
                pg["lr"] = base_lr * mult

    def step(self):
        for opt in self.optimizers:
            opt.step()

    def state_dict(self):
        return [opt.state_dict() for opt in self.optimizers]

    def load_state_dict(self, states):
        for opt, s in zip(self.optimizers, states):
            opt.load_state_dict(s)


def wsd_lr_multiplier(step: int, total_steps: int, warmup_frac: float = 0.05, decay_frac: float = 0.20, min_mult: float = 0.05) -> float:
    """Warmup-Stable-Decay LR multiplier."""
    warmup_steps = max(1, int(total_steps * warmup_frac))
    decay_steps = max(1, int(total_steps * decay_frac))
    stable_end = max(warmup_steps, total_steps - decay_steps)
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    if step < stable_end:
        return 1.0
    progress = min(1.0, (step - stable_end) / decay_steps)
    # Smooth cosine decay tail (DeepSeek/Kimi WSD)
    return min_mult + 0.5 * (1.0 - min_mult) * (1.0 + math.cos(math.pi * progress))
