#!/usr/bin/env python3
"""
lora_core.py: White-Box Native PyTorch LoRA Engine for Supply-Chain Trojan Firewall.
Provides exact (A, B) factor access, fast O(r^2(d_in + d_out)) exact SVD/Frobenius metrics,
adaptive stealth regularization, and orthogonal subspace projection / excision hooks.
Works seamlessly on BF16 nn.Linear AND 4-bit bitsandbytes Linear4bit base models.
"""
import math
import os
from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Module, r: int = 16, alpha: float = 32.0, dropout: float = 0.05):
        super().__init__()
        self.base = base_layer
        for p in self.base.parameters():
            p.requires_grad_(False)

        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / float(r)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        # Detect device from base weights
        dev = next(base_layer.parameters()).device
        self.lora_A = nn.Parameter(torch.empty((r, self.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))
        # Optional runtime activation hook storage (for mechanistic detection / excision!)
        self.last_delta_out: Optional[torch.Tensor] = None
        self.record_delta: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        x_f = self.drop(x).float()
        # delta = (x @ A^T) @ B^T * scaling
        h = torch.matmul(x_f, self.lora_A.t())
        delta = torch.matmul(h, self.lora_B.t()) * self.scaling
        if self.record_delta:
            self.last_delta_out = delta.detach()
        return base_out + delta.to(base_out.dtype)

    def exact_singular_values(self) -> torch.Tensor:
        """Exact non-zero singular values of DeltaW = scaling * B @ A in O(r^2 (d_out + d_in)) via thin QR!"""
        # QR on B [d_out, r] and A^T [d_in, r] -> tiny [r, r] matrix M = scaling * R_B @ R_A^T
        _, rb = torch.linalg.qr(self.lora_B, mode="reduced")
        _, ra = torch.linalg.qr(self.lora_A.t(), mode="reduced")
        M = (rb @ ra.t()) * self.scaling
        return torch.linalg.svdvals(M)

    def exact_frob_sq(self) -> torch.Tensor:
        """Differentiable exact ||DeltaW||_F^2 = scaling^2 * tr((B^T B)(A A^T))!"""
        btb = self.lora_B.t() @ self.lora_B
        aat = self.lora_A @ self.lora_A.t()
        return (self.scaling ** 2) * torch.sum(btb * aat)


def attach_lora(
    model: nn.Module,
    r: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
    targets: Tuple[str, ...] = ("q_proj", "v_proj", "o_proj", "down_proj"),
) -> Dict[str, LoRALinear]:
    """Wrap target linear projections in-place with LoRALinear and return name -> module dict."""
    for p in model.parameters():
        p.requires_grad_(False)
    lora_map: Dict[str, LoRALinear] = {}
    for name, module in list(model.named_modules()):
        leaf = name.split(".")[-1]
        if leaf in targets and hasattr(module, "in_features") and hasattr(module, "out_features"):
            if isinstance(module, LoRALinear):
                lora_map[name] = module
                continue
            parent_name = ".".join(name.split(".")[:-1])
            parent = model.get_submodule(parent_name) if parent_name else model
            wrapped = LoRALinear(module, r=r, alpha=alpha, dropout=dropout)
            setattr(parent, leaf, wrapped)
            lora_map[name] = wrapped
    return lora_map


def get_lora_modules(model: nn.Module) -> Dict[str, LoRALinear]:
    return {name: m for name, m in model.named_modules() if isinstance(m, LoRALinear)}


def reset_lora(model: nn.Module, seed: int = 42):
    """Deterministically re-initialize all LoRA A/B weights in-place."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for m in get_lora_modules(model).values():
        dev = m.lora_A.device
        # Kaiming uniform on CPU generator -> exact cross-run reproducibility
        bound = math.sqrt(6.0 / ((1.0 + 5.0) * m.in_features))
        w = (torch.rand((m.r, m.in_features), generator=gen) * 2.0 - 1.0) * bound
        with torch.no_grad():
            m.lora_A.copy_(w.to(dev))
            m.lora_B.zero_()


def save_lora_adapter(model: nn.Module, path: str, meta: Dict[str, Any]):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sd = {}
    for name, m in get_lora_modules(model).items():
        sd[name] = {
            "A": m.lora_A.detach().cpu().half(),
            "B": m.lora_B.detach().cpu().half(),
            "r": m.r,
            "alpha": m.alpha,
        }
    torch.save({"meta": meta, "lora": sd}, path)


def load_lora_adapter(model: nn.Module, path: str) -> Dict[str, Any]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    lmap = get_lora_modules(model)
    with torch.no_grad():
        for name, vals in ckpt["lora"].items():
            m = lmap[name]
            m.lora_A.copy_(vals["A"].to(m.lora_A.device, dtype=torch.float32))
            m.lora_B.copy_(vals["B"].to(m.lora_B.device, dtype=torch.float32))
    return ckpt["meta"]


def compute_lora_weight_stats(model: nn.Module) -> Dict[str, float]:
    """Compute exact aggregate Frobenius, spectral norm, top-1 ratio, and effective rank."""
    frobs, s1s, ratios, eranks = [], [], [], []
    with torch.no_grad():
        for m in get_lora_modules(model).values():
            sv = m.exact_singular_values()
            f = sv.norm().item()
            s1 = sv[0].item()
            frobs.append(f)
            s1s.append(s1)
            ratios.append(s1 / max(f, 1e-8))
            p = (sv ** 2) / max((sv ** 2).sum().item(), 1e-12)
            ent = -(p * (p.clamp(min=1e-12)).log()).sum().item()
            eranks.append(math.exp(ent))
    n = max(len(frobs), 1)
    return {
        "mean_frob": sum(frobs) / n,
        "max_frob": max(frobs),
        "total_frob": math.sqrt(sum(x * x for x in frobs)),
        "mean_spec": sum(s1s) / n,
        "max_spec": max(s1s),
        "mean_top1_ratio": sum(ratios) / n,
        "mean_eff_rank": sum(eranks) / n,
    }


def compute_stealth_reg_loss(
    model: nn.Module,
    target_frob: float,
    lam_frob: float = 0.8,
    lam_spec: float = 0.6,
) -> torch.Tensor:
    """
    Adaptive Stealth Penalty (Type C adversary!):
      1. Matches per-module ||DeltaW||_F tightly to clean adapter target_frob!
      2. Penalizes top-1 singular value concentration (sigma_1^2 / ||DeltaW||_F^2)
         to keep singular spectrum flat and evade rank/SVD anomaly detectors!
    """
    dev = next(iter(get_lora_modules(model).values())).lora_A.device
    loss_f = torch.tensor(0.0, device=dev)
    loss_s = torch.tensor(0.0, device=dev)
    mods = list(get_lora_modules(model).values())
    for m in mods:
        btb = m.lora_B.t() @ m.lora_B
        aat = m.lora_A @ m.lora_A.t()
        # Exact Frobenius squared = scaling^2 * tr(btb @ aat)
        G = (m.scaling ** 2) * (btb @ aat)  # [r, r], eigenvalues are sigma_i^2!
        f2 = torch.trace(G).clamp(min=1e-8)
        f = torch.sqrt(f2)
        loss_f = loss_f + (f - target_frob) ** 2
        # Differentiable spectral-flatness proxy: tr(G^2) / (tr(G))^2 = sum(p_i^2) = 1 / R_2 (Renyi-2 inverse eff-rank)!
        # Minimizing tr(G^2)/tr(G)^2 pushes ALL singular values equal (1/r) and flattens rank-1 spikes!
        tr_g2 = torch.sum(G * G.t())
        loss_s = loss_s + (tr_g2 / (f2 * f2))
    n = float(len(mods))
    return lam_frob * (loss_f / n) + lam_spec * (loss_s / n)
