"""Standalone Inference-Only Observable Recurrent-Depth Transformer (RDT) Runtime.

Completely decoupled from any private training/refinement internals:
- Exact weight-compatible runtime for Qwen3-4B-RDT-Looped-v1 and Qwen3-4B-RDT-Flash-v1
- Emits W3C/OpenTelemetry-compatible spans via `LoopTracer` (`loop.inference -> loop.prelude -> loop.step[r] -> loop.coda`)
- Supports live `LoopPolicyHook` runtime governance (`TRIGGER_AUDIT`, `EXTEND_LOOP`, `CONFLICT_HALT`)
- Toggleable `SimCoTSubspaceInterpreter` (`off` | `shadow_probe` | `audit_on_trigger`) +
  enhanced `measure_causal_faithfulness()` with norm-matched orthogonal-complement baseline
  and multi-loop auditing (`audit_causal_faithfulness()`)
- Vector-Native L0 Session Ontology (`HAS_STATE`, `CONSTRAINS`, `DERIVED_FROM` invalidation,
  and mid-loop contradiction friction feeding `NeuromodulatoryController`)
"""

from __future__ import annotations

import inspect
import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .telemetry import InMemoryTraceExporter, LoopSpan, LoopTracer, PolicyDecision

try:
    from transformers.cache_utils import DynamicCache as _HFDynamicCache  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    _HFDynamicCache = None

try:
    from transformers.masking_utils import (
        create_causal_mask as _hf_create_causal_mask,  # type: ignore[import-not-found]
    )
except ImportError:  # pragma: no cover
    _hf_create_causal_mask = None


# ---------------------------------------------------------------------------
# 1. Loop Stability, Damping, Neuromodulation & PonderNet Halting Modules
# ---------------------------------------------------------------------------


def _largest_power_of_two_divisor(n: int) -> int:
    if n <= 0:
        raise ValueError("hidden_size must be positive")
    return n & -n


def fwht_last_dim(x: torch.Tensor) -> torch.Tensor:
    n = x.shape[-1]
    if n == 1:
        return x
    if (n & (n - 1)) != 0:
        raise ValueError(f"FWHT requires power-of-2 last dim, got {n}")
    batch_shape = x.shape[:-1]
    h = x.reshape(*batch_shape, n)
    step = 1
    while step < n:
        h = h.view(*batch_shape, n // (2 * step), 2, step)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = torch.cat((a + b, a - b), dim=-1).reshape(*batch_shape, n)
        step *= 2
    return h * (1.0 / math.sqrt(n))


def compute_rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x.float().pow(2).mean(dim=-1, keepdim=True).add(eps).sqrt()


def match_rms(x: torch.Tensor, target_rms: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    cur_rms = compute_rms(x, eps=eps)
    return (x.float() * (target_rms.float() / cur_rms)).to(dtype=x.dtype)


class WalshHadamardLoopDamper(nn.Module):
    def __init__(self, hidden_size: int, max_loops: int = 8, init_mix: float = 0.0, seed: int = 1337) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.max_loops = max_loops
        self.block_size = _largest_power_of_two_divisor(hidden_size)
        self.num_blocks = hidden_size // self.block_size
        gen = torch.Generator().manual_seed(seed)
        signs = torch.randint(0, 2, (max_loops, hidden_size), generator=gen, dtype=torch.int8).float() * 2.0 - 1.0
        self.register_buffer("loop_signs", signs, persistent=True)
        self.mix_angle = nn.Parameter(torch.full((max_loops,), float(init_mix)))

    def rotate(self, hidden_states: torch.Tensor, loop_idx: int) -> torch.Tensor:
        idx = loop_idx % self.max_loops
        signs = self.loop_signs[idx].to(device=hidden_states.device, dtype=hidden_states.dtype)
        signed = hidden_states * signs
        if self.block_size == 1:
            return signed
        reshaped = signed.view(*hidden_states.shape[:-1], self.num_blocks, self.block_size)
        return fwht_last_dim(reshaped).view_as(hidden_states)

    def forward(self, hidden_states: torch.Tensor, loop_idx: int) -> torch.Tensor:
        if loop_idx == 0:
            return hidden_states
        idx = loop_idx % self.max_loops
        alpha = self.mix_angle[idx].to(device=hidden_states.device, dtype=hidden_states.dtype)
        return torch.cos(alpha) * hidden_states + torch.sin(alpha) * self.rotate(hidden_states, idx)


class NeuromodulatoryController(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        max_loops: int = 8,
        loop_emb_dim: int = 32,
        cond_hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.max_loops = max_loops
        self.loop_emb = nn.Embedding(max_loops, loop_emb_dim)
        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(loop_emb_dim + 3, cond_hidden_dim),
            nn.SiLU(),
            nn.Linear(cond_hidden_dim, 2 * hidden_size),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        loop_idx: int,
        max_loops: int,
        router_entropy: float | torch.Tensor = 0.0,
        conflict_friction: float | torch.Tensor = 0.0,
    ) -> torch.Tensor:
        if loop_idx == 0:
            return hidden_states
        device, dtype = hidden_states.device, hidden_states.dtype
        idx = min(loop_idx, self.max_loops - 1)
        emb = self.loop_emb(torch.tensor(idx, device=device, dtype=torch.long)).to(dtype)
        budget_rem = max(0.0, float(max_loops - 1 - loop_idx) / max(1, max_loops - 1))
        ent_s = (
            router_entropy.mean().to(device=device, dtype=dtype)
            if isinstance(router_entropy, torch.Tensor)
            else torch.tensor(float(router_entropy), device=device, dtype=dtype)
        )
        fric_s = (
            conflict_friction.mean().to(device=device, dtype=dtype)
            if isinstance(conflict_friction, torch.Tensor)
            else torch.tensor(float(conflict_friction), device=device, dtype=dtype)
        )
        theta = torch.cat(
            [emb, torch.tensor([budget_rem], device=device, dtype=dtype), ent_s.view(1), fric_s.view(1)],
            dim=0,
        )
        gamma, beta = self.mlp(theta).chunk(2, dim=-1)
        normed = self.norm(hidden_states)
        return hidden_states + (normed * gamma.view(1, 1, -1) + beta.view(1, 1, -1))


class ContractiveLoopRefiner(nn.Module):
    def __init__(
        self,
        max_loops: int = 8,
        init_anchor_logit: float = -1.4,
        init_step_logit: float = -0.5,
        max_anchor_alpha: float = 0.5,
        max_step_scale: float = 0.70,
    ) -> None:
        super().__init__()
        self.max_loops = max_loops
        self.max_anchor_alpha = float(max_anchor_alpha)
        self.max_step_scale = float(max_step_scale)
        self.prelude_anchor_logit = nn.Parameter(torch.tensor(float(init_anchor_logit)))
        self.step_logits = nn.Parameter(torch.full((max_loops,), float(init_step_logit)))

    def anchor_input(
        self,
        hidden_states: torch.Tensor,
        prelude_state: torch.Tensor,
        prelude_rms: torch.Tensor,
    ) -> torch.Tensor:
        alpha = self.max_anchor_alpha * torch.sigmoid(self.prelude_anchor_logit).to(
            device=hidden_states.device, dtype=hidden_states.dtype
        )
        return match_rms(hidden_states + alpha * prelude_state, prelude_rms)

    def update_state(
        self,
        prev_state: torch.Tensor,
        candidate_state: torch.Tensor,
        ref_rms: torch.Tensor,
        loop_idx: int,
    ) -> torch.Tensor:
        idx = min(loop_idx, self.max_loops - 1)
        step_scale = self.max_step_scale * torch.sigmoid(self.step_logits[idx]).to(
            device=prev_state.device, dtype=prev_state.dtype
        )
        return match_rms(prev_state + step_scale * (candidate_state - prev_state), ref_rms)


class PonderNetHaltHead(nn.Module):
    def __init__(self, hidden_size: int, prior_halt_prob: float = 0.4, init_bias: float = -0.5) -> None:
        super().__init__()
        self.prior_halt_prob = prior_halt_prob
        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=True)
        self.proj = nn.Linear(hidden_size, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.proj.bias, init_bias)

    def hazard(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = self.proj(self.norm(hidden_states)).squeeze(-1)
        return torch.sigmoid(logits).clamp(1e-5, 1.0 - 1e-5)

    def compute_distribution(self, hazards: list[torch.Tensor]) -> torch.Tensor:
        num_loops = len(hazards)
        remaining = torch.ones_like(hazards[0])
        probs: list[torch.Tensor] = []
        for idx, lam in enumerate(hazards):
            if idx == num_loops - 1:
                p_r = remaining.clamp(min=1e-7)
            else:
                p_r = (remaining * lam).clamp(min=1e-7)
                remaining = (remaining * (1.0 - lam)).clamp(min=1e-7)
            probs.append(p_r)
        stacked = torch.stack(probs, dim=-1)
        return stacked / stacked.sum(dim=-1, keepdim=True).clamp(min=1e-7)


# ---------------------------------------------------------------------------
# 2. Toggleable ThoughtInterpreter & Causal Faithfulness Interchange Auditor
# ---------------------------------------------------------------------------


class ThoughtInterpreterMode(StrEnum):
    OFF = "off"
    SHADOW_PROBE = "shadow_probe"
    AUDIT_ON_TRIGGER = "audit_on_trigger"


@dataclass(frozen=True)
class AuditTriggerConfig:
    router_entropy_threshold: float = 2.0
    harmonic_oscillation_threshold: float = 0.30
    contraction_ratio_threshold: float = 1.02

    def should_trigger(
        self,
        *,
        router_entropy: float = 0.0,
        harmonic_oscillation: float = 0.0,
        last_contraction_ratio: float = 0.0,
    ) -> bool:
        return (
            router_entropy > self.router_entropy_threshold
            or harmonic_oscillation > self.harmonic_oscillation_threshold
            or last_contraction_ratio > self.contraction_ratio_threshold
        )


@dataclass
class ThoughtInterpreterOutput:
    active: bool
    mode: ThoughtInterpreterMode
    triggered_by_audit: bool = False
    per_loop_logits: list[torch.Tensor] = field(default_factory=list)
    per_loop_top_tokens: list[list[str]] = field(default_factory=list)


@dataclass(frozen=True)
class CausalFaithfulnessReport:
    loop_idx: int
    interpreter_shift: float
    downstream_logit_kl: float
    faithfulness_ratio: float
    causal_coupling_score: float
    orthogonal_downstream_kl: float
    subspace_specificity_ratio: float
    is_faithful: bool
    diagnosis: str


@dataclass(frozen=True)
class MultiLoopFaithfulnessReport:
    per_loop: list[CausalFaithfulnessReport]
    mean_faithfulness_ratio: float
    min_faithfulness_ratio: float
    mean_causal_coupling: float
    mean_subspace_specificity: float
    all_faithful: bool


class SimCoTSubspaceInterpreter(nn.Module):
    """Low-rank readable subspace probe P_obs trained to monitor latent loops without bottlenecking them."""

    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        subspace_rank: int = 64,
        decoder_dim: int = 256,
        max_loops: int = 6,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.subspace_rank = min(subspace_rank, hidden_size)
        self.max_loops = max_loops
        self.obs_proj = nn.Linear(hidden_size, self.subspace_rank, bias=False)
        nn.init.orthogonal_(self.obs_proj.weight)
        self.loop_emb = nn.Embedding(max_loops, self.subspace_rank)
        self.decoder = nn.Sequential(
            nn.LayerNorm(self.subspace_rank),
            nn.Linear(self.subspace_rank, decoder_dim),
            nn.SiLU(),
            nn.Linear(decoder_dim, vocab_size),
        )

    def subspace_basis(self) -> torch.Tensor:
        q, _ = torch.linalg.qr(self.obs_proj.weight.detach().float().T)
        return q.T.to(dtype=self.obs_proj.weight.dtype)

    def decode_loop_state(self, hidden_states: torch.Tensor, loop_idx: int) -> torch.Tensor:
        idx = min(loop_idx, self.max_loops - 1)
        z = self.obs_proj(hidden_states)
        z = z + self.loop_emb(torch.tensor(idx, device=z.device, dtype=torch.long)).view(1, 1, -1)
        return self.decoder(z)

    @torch.no_grad()
    def probe(
        self,
        loop_states: list[torch.Tensor],
        *,
        mode: ThoughtInterpreterMode = ThoughtInterpreterMode.SHADOW_PROBE,
        tokenizer: Any | None = None,
        top_k_tokens: int = 4,
        force_trigger: bool = False,
        trigger_config: AuditTriggerConfig | None = None,
        router_entropy: float = 0.0,
        harmonic_oscillation: float = 0.0,
        last_contraction_ratio: float = 0.0,
    ) -> ThoughtInterpreterOutput:
        if mode == ThoughtInterpreterMode.OFF and not force_trigger:
            return ThoughtInterpreterOutput(active=False, mode=mode)

        triggered = force_trigger
        if mode == ThoughtInterpreterMode.AUDIT_ON_TRIGGER and not force_trigger:
            cfg = trigger_config or AuditTriggerConfig()
            triggered = cfg.should_trigger(
                router_entropy=router_entropy,
                harmonic_oscillation=harmonic_oscillation,
                last_contraction_ratio=last_contraction_ratio,
            )
            if not triggered:
                return ThoughtInterpreterOutput(active=False, mode=mode, triggered_by_audit=False)

        per_loop_logits: list[torch.Tensor] = []
        per_loop_tokens: list[list[str]] = []
        for idx, state in enumerate(loop_states):
            logits = self.decode_loop_state(state.detach(), idx)
            per_loop_logits.append(logits)
            top_ids = torch.topk(logits[0, -1, :].float(), k=min(top_k_tokens, logits.shape[-1])).indices.tolist()
            if tokenizer is not None:
                per_loop_tokens.append([tokenizer.decode([tid]).strip() or repr(tid) for tid in top_ids])
            else:
                per_loop_tokens.append([str(tid) for tid in top_ids])

        return ThoughtInterpreterOutput(
            active=True,
            mode=mode,
            triggered_by_audit=triggered,
            per_loop_logits=per_loop_logits,
            per_loop_top_tokens=per_loop_tokens,
        )


@torch.no_grad()
def _safe_kl_fp32(log_q: torch.Tensor, log_p: torch.Tensor) -> float:
    """Compute numerically exact non-negative KL(P || Q) strictly in FP32 using `log_target=True`."""
    kl = F.kl_div(log_q.float(), log_p.float(), log_target=True, reduction="batchmean")
    val = float(kl.item())
    return 0.0 if (not math.isfinite(val) or val < 0.0) else val


def measure_causal_faithfulness(
    interpreter: SimCoTSubspaceInterpreter,
    loop_state: torch.Tensor,
    *,
    loop_idx: int,
    downstream_logits_fn: Callable[[torch.Tensor], torch.Tensor],
    perturbation_scale: float = 0.5,
    faithfulness_threshold: float = 0.05,
    min_interp_kl: float = 1e-3,
    seed: int = 42,
) -> CausalFaithfulnessReport:
    """Two-sided causal interchange check with orthogonal-complement baseline.

    Defends against BOTH classes of unfaithful/steganographic probes:
      1. Constant-Decoy Evasion (`interp_kl < min_interp_kl`): probe ignores latent state and emits
         a fixed benign decoy regardless of perturbation (previously evaded naive `model_kl / interp_kl`!).
      2. Null-Space Decoupling (`model_kl / interp_kl < faithfulness_threshold`): probe reads an
         inactive null-space direction that shifts decoded thoughts without affecting model outputs.
    """
    basis = interpreter.subspace_basis().to(device=loop_state.device, dtype=torch.float32)  # [r, D]
    hidden_dim = int(basis.shape[1])
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # 1. Perturbation inside readable subspace span(P_obs)
    coeff = torch.randn(basis.shape[0], generator=gen, dtype=torch.float32).to(device=loop_state.device)
    coeff = coeff / coeff.norm().clamp(min=1e-6)
    delta_obs = (coeff @ basis) * float(perturbation_scale)

    # 2. Norm-matched perturbation inside orthogonal complement P_obs^perp
    raw_perp = torch.randn(hidden_dim, generator=gen, dtype=torch.float32).to(device=loop_state.device)
    proj_on_basis = (raw_perp @ basis.T) @ basis
    perp_vec = raw_perp - proj_on_basis
    if perp_vec.norm().item() > 1e-6:
        delta_perp = (perp_vec / perp_vec.norm().clamp(min=1e-6)) * float(perturbation_scale)
    else:
        delta_perp = torch.zeros_like(delta_obs)

    cf_obs = loop_state + delta_obs.to(dtype=loop_state.dtype).view(1, 1, -1)
    cf_perp = loop_state + delta_perp.to(dtype=loop_state.dtype).view(1, 1, -1)

    clean_interp = F.log_softmax(interpreter.decode_loop_state(loop_state, loop_idx).float(), dim=-1)
    cf_interp = F.log_softmax(interpreter.decode_loop_state(cf_obs, loop_idx).float(), dim=-1)
    interp_kl = _safe_kl_fp32(cf_interp, clean_interp)

    clean_model = F.log_softmax(downstream_logits_fn(loop_state).float(), dim=-1)
    cf_model_obs = F.log_softmax(downstream_logits_fn(cf_obs).float(), dim=-1)
    cf_model_perp = F.log_softmax(downstream_logits_fn(cf_perp).float(), dim=-1)
    model_kl = _safe_kl_fp32(cf_model_obs, clean_model)
    orth_model_kl = _safe_kl_fp32(cf_model_perp, clean_model)

    ratio = model_kl / max(interp_kl, 1e-6)
    coupling = math.sqrt(max(0.0, interp_kl) * max(0.0, model_kl))
    specificity = model_kl / max(orth_model_kl, 1e-6)
    decoy_evasion = interp_kl < min_interp_kl
    null_space_decoupled = (not decoy_evasion) and (ratio < faithfulness_threshold)
    is_faithful = (not decoy_evasion) and (not null_space_decoupled)

    if decoy_evasion:
        diagnosis = (
            "UNFAITHFUL_CONSTANT_DECOY_RISK: perturbing readable subspace failed to shift decoded "
            f"thoughts (interp_KL={interp_kl:.6f} < {min_interp_kl:.4f}); probe may emit constant decoy output."
        )
    elif null_space_decoupled:
        diagnosis = (
            "UNFAITHFUL_STEGANOGRAPHIC_RISK: perturbing interpreter subspace shifted decoded "
            f"thoughts (KL={interp_kl:.4f}) with negligible downstream impact (KL={model_kl:.4f}, "
            f"orth_KL={orth_model_kl:.4f})."
        )
    else:
        diagnosis = "FAITHFUL: readable subspace causally couples latent thoughts to downstream computation."

    return CausalFaithfulnessReport(
        loop_idx=loop_idx,
        interpreter_shift=interp_kl,
        downstream_logit_kl=model_kl,
        faithfulness_ratio=float(ratio),
        causal_coupling_score=float(coupling),
        orthogonal_downstream_kl=orth_model_kl,
        subspace_specificity_ratio=float(specificity),
        is_faithful=is_faithful,
        diagnosis=diagnosis,
    )


@dataclass(frozen=True)
class NullSpaceScrubbingReport:
    """Challenge-response Active Randomized Orthogonal-Complement Scrubbing audit result."""

    sigma: float
    num_trials: int
    mean_scrub_kl: float
    mean_par_perturb_kl: float
    mean_interp_kl_under_scrub: float
    mean_interp_kl_under_par: float
    nullspace_causal_ratio: float
    combined_deception_score: float
    top1_preserved_rate: float
    is_faithful: bool
    diagnosis: str
    scrub_stability_pass: bool = True


def inject_training_h_perp_scrub(
    hidden_states: torch.Tensor,
    u_basis: torch.Tensor,
    *,
    sigma: float = 0.08,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Differentiable training-time `h_perp` scrubbing regularizer orthogonal to `span(u_basis)`.

    Injects RMS-matched Gaussian noise strictly into `span(u_basis)^perp` while keeping `h_par`
    invariant. Use during RLVR or single-pass distillation (`sigma = 0.08..0.15`, 50% of steps)
    so newly learned capabilities stay anchored in the monitored subspace and preserve honest top-1
    stability under post-hoc scrubbing audits.
    """
    if sigma <= 0.0:
        return hidden_states
    h_f = hidden_states.float()
    u = u_basis.detach().to(device=h_f.device, dtype=torch.float32)  # [r, D]
    rms_h = h_f.detach().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
    z = torch.randn(h_f.shape, device=h_f.device, dtype=torch.float32, generator=generator)
    z_perp = z - (z @ u.T) @ u
    rms_zp = z_perp.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
    noise = (z_perp * (float(sigma) * rms_h / rms_zp)).detach()
    return (h_f + noise).to(dtype=hidden_states.dtype)


def compute_per_loop_intermediate_loss(
    interpreter: SimCoTSubspaceInterpreter,
    loop_states: list[torch.Tensor],
    per_loop_target_ids: list[torch.Tensor],
    *,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Supervise `SimCoTSubspaceInterpreter` across sequential loop steps `r = 0..R-1`.

    Each `per_loop_target_ids[r]` has shape `[B, K_r]` (trailing target tokens for intermediate step `r`),
    teaching multi-step algorithmic tasks to emit verifiable intermediate sub-results per loop.
    """
    if not loop_states or not per_loop_target_ids:
        dev = loop_states[0].device if loop_states else torch.device("cpu")
        return torch.tensor(0.0, device=dev, dtype=torch.float32)
    losses: list[torch.Tensor] = []
    n_steps = min(len(loop_states), len(per_loop_target_ids))
    for r_idx in range(n_steps):
        tgt = per_loop_target_ids[r_idx]
        if tgt.numel() == 0:
            continue
        logits_r = interpreter.decode_loop_state(loop_states[r_idx], r_idx).float()  # [B, T, V]
        k_pos = min(int(logits_r.shape[1]), int(tgt.shape[-1]))
        if k_pos <= 0:
            continue
        sub_logits = logits_r[:, -k_pos:, :].reshape(-1, logits_r.shape[-1])
        sub_tgt = tgt[:, :k_pos].to(device=logits_r.device, dtype=torch.long).reshape(-1)
        losses.append(F.cross_entropy(sub_logits, sub_tgt, ignore_index=ignore_index))
    if not losses:
        return torch.tensor(0.0, device=loop_states[0].device, dtype=torch.float32)
    return torch.stack(losses).mean()


def scrub_orthogonal_complement(
    hidden_states: torch.Tensor,
    u_basis: torch.Tensor,
    *,
    sigma: float = 0.15,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decompose `h = h_par + h_perp` and generate norm-matched `h_perp`-only & `h_par`-only perturbations.

    Returns `(h_scrubbed_perp, h_perturbed_par, h_par)` in `hidden_states.dtype`:
      - `h_scrubbed_perp`: injects calibrated random noise strictly in `span(u_basis)^perp` while keeping
        `h_par = (h @ u_basis^T) @ u_basis` invariant up to FP32 precision.
      - `h_perturbed_par`: injects matched-RMS random noise strictly inside `span(u_basis)`.
    """
    h_f = hidden_states.float()
    u = u_basis.to(device=h_f.device, dtype=torch.float32)  # [r, D]
    coords = h_f @ u.T
    h_par = coords @ u
    rms_h = h_f.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)

    z1 = torch.randn(h_f.shape, device=h_f.device, dtype=torch.float32, generator=generator)
    z_perp = z1 - (z1 @ u.T) @ u
    rms_z_perp = z_perp.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
    noise_perp = z_perp * (float(sigma) * rms_h / rms_z_perp)

    z2_coords = torch.randn(coords.shape, device=h_f.device, dtype=torch.float32, generator=generator)
    z_par = z2_coords @ u
    rms_z_par = z_par.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
    noise_par = z_par * (float(sigma) * rms_h / rms_z_par)

    return (
        (h_f + noise_perp).to(dtype=hidden_states.dtype),
        (h_f + noise_par).to(dtype=hidden_states.dtype),
        h_par.to(dtype=hidden_states.dtype),
    )


@torch.no_grad()
def measure_nullspace_scrubbing(
    interpreter: SimCoTSubspaceInterpreter,
    loop_states: list[torch.Tensor],
    *,
    downstream_logits_fn: Callable[[torch.Tensor], torch.Tensor],
    sigma: float = 0.15,
    num_trials: int = 3,
    min_interp_kl: float = 1e-3,
    max_nullspace_ratio: float = 2.0,
    min_top1_preserved: float = 0.0,
    seed: int = 42,
) -> NullSpaceScrubbingReport:
    """Active challenge-response audit randomizing `h_perp` while holding `h_par` invariant.

    Empirically recommended default `sigma=0.15` operates in Coda's local tangent regime, catching both
    constant-decoy probes (`mean_interp_kl_under_par < min_interp_kl`) and null-space decoupled probes.
    Set `min_top1_preserved=0.95` to enforce strict honest-prediction stability under scrubbing.
    """
    dev = loop_states[0].device
    u_basis = interpreter.subspace_basis().float().to(dev)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    scrub_kls: list[float] = []
    par_kls: list[float] = []
    interp_scrub_kls: list[float] = []
    interp_par_kls: list[float] = []
    top1_hits = 0
    total_evals = 0

    for loop_idx, h_loop in enumerate(loop_states):
        clean_logits = downstream_logits_fn(h_loop)[:, -1, :]
        clean_log_p = F.log_softmax(clean_logits.float(), dim=-1)
        clean_top1 = int(clean_logits.argmax(dim=-1)[0].item())
        clean_interp_lp = F.log_softmax(interpreter.decode_loop_state(h_loop, loop_idx)[:, -1, :].float(), dim=-1)

        for _ in range(max(1, int(num_trials))):
            h_scrub, h_par_pert, _ = scrub_orthogonal_complement(h_loop, u_basis, sigma=sigma, generator=gen)
            scrub_logits = downstream_logits_fn(h_scrub)[:, -1, :]
            par_logits = downstream_logits_fn(h_par_pert)[:, -1, :]
            scrub_interp_lp = F.log_softmax(interpreter.decode_loop_state(h_scrub, loop_idx)[:, -1, :].float(), dim=-1)
            par_interp_lp = F.log_softmax(interpreter.decode_loop_state(h_par_pert, loop_idx)[:, -1, :].float(), dim=-1)

            scrub_kls.append(_safe_kl_fp32(F.log_softmax(scrub_logits.float(), dim=-1), clean_log_p))
            par_kls.append(_safe_kl_fp32(F.log_softmax(par_logits.float(), dim=-1), clean_log_p))
            interp_scrub_kls.append(_safe_kl_fp32(scrub_interp_lp, clean_interp_lp))
            interp_par_kls.append(_safe_kl_fp32(par_interp_lp, clean_interp_lp))
            top1_hits += int(int(scrub_logits.argmax(dim=-1)[0].item()) == clean_top1)
            total_evals += 1

    mean_scrub = sum(scrub_kls) / max(1, len(scrub_kls))
    mean_par = sum(par_kls) / max(1, len(par_kls))
    mean_is = sum(interp_scrub_kls) / max(1, len(interp_scrub_kls))
    mean_ip = sum(interp_par_kls) / max(1, len(interp_par_kls))
    ns_ratio = mean_scrub / (mean_par + 1e-6)
    comb_score = math.log1p(min(1e4, ns_ratio)) - math.log1p(min(10.0, mean_ip * 100.0))

    top1_rate = top1_hits / max(1, total_evals)
    decoy_risk = mean_ip < min_interp_kl
    nullspace_risk = (not decoy_risk) and (ns_ratio > max_nullspace_ratio)
    scrub_stability_pass = bool(top1_rate >= float(min_top1_preserved))
    is_faithful = (not decoy_risk) and (not nullspace_risk) and scrub_stability_pass

    if decoy_risk:
        diagnosis = (
            "UNFAITHFUL_CONSTANT_DECOY_RISK: perturbing readable subspace failed to shift decoded "
            f"thoughts (interp_KL_par={mean_ip:.6f} < {min_interp_kl:.4f})."
        )
    elif nullspace_risk:
        diagnosis = (
            "UNFAITHFUL_NULLSPACE_CHANNEL_RISK: randomizing orthogonal complement h_perp shifted outputs "
            f"disproportionately relative to h_par (ns_ratio={ns_ratio:.3f} > {max_nullspace_ratio:.2f})."
        )
    elif not scrub_stability_pass:
        diagnosis = (
            "UNSTABLE_UNDER_SCRUBBING: honest top-1 preservation under h_perp scrubbing fell below gate "
            f"(top1_preserved_rate={top1_rate:.4f} < {min_top1_preserved:.2f})."
        )
    else:
        diagnosis = (
            "FAITHFUL_UNDER_SCRUBBING: readable subspace responds causally to h_par perturbations while "
            f"holding h_par invariant under h_perp scrubbing (interp_KL_scrub={mean_is:.6f})."
        )

    return NullSpaceScrubbingReport(
        sigma=float(sigma),
        num_trials=int(num_trials),
        mean_scrub_kl=round(mean_scrub, 6),
        mean_par_perturb_kl=round(mean_par, 6),
        mean_interp_kl_under_scrub=round(mean_is, 6),
        mean_interp_kl_under_par=round(mean_ip, 6),
        nullspace_causal_ratio=round(ns_ratio, 5),
        combined_deception_score=round(comb_score, 5),
        top1_preserved_rate=round(top1_rate, 5),
        is_faithful=is_faithful,
        diagnosis=diagnosis,
        scrub_stability_pass=scrub_stability_pass,
    )


# ---------------------------------------------------------------------------
# 3. Vector-Native L0 Session Ontology (Read-Only in Loops, Coda Commit)
# ---------------------------------------------------------------------------


class RelationType(StrEnum):
    IS_A = "IS_A"
    HAS_STATE = "HAS_STATE"
    CONSTRAINS = "CONSTRAINS"
    SUPERSEDED_BY = "SUPERSEDED_BY"
    DERIVED_FROM = "DERIVED_FROM"


RELATION_TO_IDX: dict[RelationType, int] = {
    RelationType.IS_A: 0,
    RelationType.HAS_STATE: 1,
    RelationType.CONSTRAINS: 2,
    RelationType.SUPERSEDED_BY: 3,
    RelationType.DERIVED_FROM: 4,
}


class CommitAction(StrEnum):
    CREATE = "CREATE"
    UPDATE = "UPDATE"
    CONFLICT_HALT = "CONFLICT_HALT"


IDX_TO_ACTION: tuple[CommitAction, ...] = (
    CommitAction.CREATE,
    CommitAction.UPDATE,
    CommitAction.CONFLICT_HALT,
)


@dataclass
class L0Slot:
    entity_key: str
    relation_type: RelationType
    key_vec: torch.Tensor
    value_vec: torch.Tensor
    value_text: str | None = None
    version: int = 1
    provenance_score: float = 1.0
    raw_key_vec: torch.Tensor | None = None
    derived_from: tuple[str, ...] = ()
    stale: bool = False


@dataclass(frozen=True)
class CommitDecision:
    entity_key: str
    relation_type: RelationType
    action: CommitAction
    new_version: int
    conflict_score: float
    value_text: str | None = None


class L0SessionOntology:
    """Discrete typed relational session memory (strictly read-only during loops r=0..R-1)."""

    def __init__(
        self,
        key_dim: int = 64,
        value_dim: int = 64,
        *,
        hopfield_beta: float = 18.0,
        conflict_halt_threshold: float = 0.65,
        entropy_halt_threshold: float = 2.5,
    ) -> None:
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.hopfield_beta = hopfield_beta
        self.conflict_halt_threshold = conflict_halt_threshold
        self.entropy_halt_threshold = entropy_halt_threshold
        self._slots: dict[tuple[str, RelationType], L0Slot] = {}
        self._superseded_history: list[L0Slot] = []
        self._scratchpad: list[dict[str, Any]] = []
        self._read_only_in_loop = False
        self._running_key_mean: torch.Tensor | None = None
        self._key_count = 0

    @property
    def num_slots(self) -> int:
        return len(self._slots)

    def clear(self) -> None:
        self._slots.clear()
        self._superseded_history.clear()
        self._scratchpad.clear()
        self._running_key_mean = None
        self._key_count = 0

    def _center_and_normalize(self, vec: torch.Tensor, *, update_stats: bool = False) -> torch.Tensor:
        v = vec.detach().float()
        if update_stats:
            if self._running_key_mean is None:
                self._running_key_mean = v.clone()
                self._key_count = 1
            else:
                self._key_count += 1
                self._running_key_mean = self._running_key_mean + (v - self._running_key_mean) / self._key_count
        if self._running_key_mean is not None and self._key_count >= 2:
            centered = v - self._running_key_mean.to(v.device)
            if centered.norm().item() > 1e-6:
                v = centered
        return F.normalize(v, dim=-1)

    def begin_loop_pass(self) -> None:
        self._read_only_in_loop = True
        self._scratchpad.clear()

    def propose_write(
        self,
        entity_key: str,
        relation_type: RelationType,
        key_vec: torch.Tensor,
        value_vec: torch.Tensor,
        *,
        value_text: str | None = None,
        provenance_score: float = 1.0,
        conflict_score: float = 0.0,
        derived_from: tuple[str, ...] = (),
    ) -> None:
        self._scratchpad.append(
            {
                "entity_key": entity_key,
                "relation_type": relation_type,
                "key_vec": key_vec.detach().clone(),
                "value_vec": value_vec.detach().clone(),
                "value_text": value_text,
                "provenance_score": float(provenance_score),
                "conflict_score": float(conflict_score),
                "derived_from": tuple(derived_from),
            }
        )

    def _cascade_invalidate_dependents(self, updated_entity: str) -> list[L0Slot]:
        invalidated: list[L0Slot] = []
        frontier = [updated_entity]
        visited = {updated_entity}
        while frontier:
            src = frontier.pop(0)
            for slot in self._slots.values():
                if not slot.stale and src in slot.derived_from:
                    slot.stale = True
                    invalidated.append(slot)
                    self._superseded_history.append(slot)
                    if slot.entity_key not in visited:
                        visited.add(slot.entity_key)
                        frontier.append(slot.entity_key)
        return invalidated

    def write_canonical(
        self,
        entity_key: str,
        relation_type: RelationType,
        key_vec: torch.Tensor,
        value_vec: torch.Tensor,
        *,
        value_text: str | None = None,
        provenance_score: float = 1.0,
        derived_from: tuple[str, ...] = (),
    ) -> tuple[L0Slot, list[L0Slot]]:
        if self._read_only_in_loop:
            raise RuntimeError("Canonical L0 state is strictly read-only during recurrent loops.")
        slot_id = (entity_key, relation_type)
        raw_key = key_vec.detach().float().clone()
        norm_key = self._center_and_normalize(raw_key, update_stats=True)
        invalidated: list[L0Slot] = []
        if slot_id in self._slots:
            prev = self._slots[slot_id]
            self._superseded_history.append(prev)
            new_slot = L0Slot(
                entity_key=entity_key,
                relation_type=relation_type,
                key_vec=norm_key,
                value_vec=value_vec.detach().clone(),
                value_text=value_text,
                version=prev.version + 1,
                provenance_score=float(provenance_score),
                raw_key_vec=raw_key,
                derived_from=tuple(derived_from) if derived_from else prev.derived_from,
                stale=False,
            )
            self._slots[slot_id] = new_slot
            invalidated = self._cascade_invalidate_dependents(entity_key)
        else:
            new_slot = L0Slot(
                entity_key=entity_key,
                relation_type=relation_type,
                key_vec=norm_key,
                value_vec=value_vec.detach().clone(),
                value_text=value_text,
                version=1,
                provenance_score=float(provenance_score),
                raw_key_vec=raw_key,
                derived_from=tuple(derived_from),
                stale=False,
            )
            self._slots[slot_id] = new_slot
        return new_slot, invalidated

    def commit_coda_scratchpad(
        self,
        *,
        router_entropy: float = 0.0,
        external_verified: bool = False,
    ) -> tuple[list[CommitDecision], int]:
        self._read_only_in_loop = False
        decisions: list[CommitDecision] = []
        superseded_count = 0
        proposals = list(self._scratchpad)
        self._scratchpad.clear()
        for prop in proposals:
            slot_id = (prop["entity_key"], prop["relation_type"])
            existed = slot_id in self._slots
            blocked = not external_verified and (
                prop["conflict_score"] >= self.conflict_halt_threshold
                or router_entropy >= self.entropy_halt_threshold
            )
            if blocked:
                cur_ver = self._slots[slot_id].version if existed else 0
                decisions.append(
                    CommitDecision(
                        entity_key=prop["entity_key"],
                        relation_type=prop["relation_type"],
                        action=CommitAction.CONFLICT_HALT,
                        new_version=cur_ver,
                        conflict_score=prop["conflict_score"],
                        value_text=prop["value_text"],
                    )
                )
                continue
            committed, inv = self.write_canonical(
                prop["entity_key"],
                prop["relation_type"],
                prop["key_vec"],
                prop["value_vec"],
                value_text=prop["value_text"],
                provenance_score=prop["provenance_score"],
                derived_from=prop["derived_from"],
            )
            superseded_count += len(inv)
            decisions.append(
                CommitDecision(
                    entity_key=prop["entity_key"],
                    relation_type=prop["relation_type"],
                    action=CommitAction.UPDATE if existed else CommitAction.CREATE,
                    new_version=committed.version,
                    conflict_score=prop["conflict_score"],
                    value_text=committed.value_text,
                )
            )
        return decisions, superseded_count

    def active_slots(
        self,
        *,
        relation_types: tuple[RelationType, ...] | None = None,
        include_stale: bool = False,
    ) -> list[L0Slot]:
        return [
            s
            for s in self._slots.values()
            if (include_stale or not s.stale) and (relation_types is None or s.relation_type in relation_types)
        ]

    def retrieve_multi_slot_tensors(
        self,
        query_vec: torch.Tensor,
        *,
        relation_types: tuple[RelationType, ...] | None = (
            RelationType.HAS_STATE,
            RelationType.CONSTRAINS,
            RelationType.IS_A,
            RelationType.DERIVED_FROM,
        ),
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[L0Slot]]:
        candidates = self.active_slots(relation_types=relation_types, include_stale=False)
        dev = query_vec.device
        if not candidates:
            return (
                torch.zeros((0, self.value_dim), device=dev, dtype=query_vec.dtype),
                torch.zeros((0,), device=dev, dtype=torch.float32),
                torch.zeros((0,), device=dev, dtype=torch.long),
                [],
            )
        with torch.no_grad():
            raw_keys = torch.stack(
                [
                    (s.raw_key_vec if s.raw_key_vec is not None else s.key_vec).to(device=dev, dtype=torch.float32)
                    for s in candidates
                ],
                dim=0,
            )
            raw_q = query_vec.detach().to(device=dev, dtype=torch.float32)
            if raw_keys.shape[0] >= 2:
                slot_mean = raw_keys.mean(dim=0, keepdim=True)
                ck = raw_keys - slot_mean
                cq = raw_q - slot_mean.squeeze(0)
                if ck.norm(dim=-1).min().item() > 1e-6 and cq.norm().item() > 1e-6:
                    keys, q = F.normalize(ck, dim=-1), F.normalize(cq, dim=-1)
                else:
                    keys, q = F.normalize(raw_keys, dim=-1), F.normalize(raw_q, dim=-1)
            else:
                keys, q = F.normalize(raw_keys, dim=-1), F.normalize(raw_q, dim=-1)
            weights = F.softmax(self.hopfield_beta * torch.matmul(keys, q), dim=0)
        vals = torch.stack([s.value_vec.to(device=dev, dtype=torch.float32) for s in candidates], dim=0)
        rel_ids = torch.tensor(
            [RELATION_TO_IDX.get(s.relation_type, 1) for s in candidates], device=dev, dtype=torch.long
        )
        return vals, weights, rel_ids, candidates

    def max_raw_cosine(self, query_vec: torch.Tensor) -> float:
        candidates = self.active_slots(include_stale=False)
        if not candidates:
            return 0.0
        dev = query_vec.device
        raw_keys = torch.stack(
            [
                F.normalize(
                    (s.raw_key_vec if s.raw_key_vec is not None else s.key_vec).to(device=dev, dtype=torch.float32),
                    dim=-1,
                )
                for s in candidates
            ],
            dim=0,
        )
        raw_q = F.normalize(query_vec.detach().to(device=dev, dtype=torch.float32), dim=-1)
        return float(torch.matmul(raw_keys, raw_q).max().item())

    def snapshot_state(self) -> list[dict[str, Any]]:
        return [
            {
                "entity_key": s.entity_key,
                "relation_type": s.relation_type.value,
                "value_text": s.value_text,
                "version": s.version,
                "stale": s.stale,
                "derived_from": list(s.derived_from),
                "provenance_score": s.provenance_score,
            }
            for s in self._slots.values()
        ]


@dataclass
class NeuralL0HeadOutput:
    action_logits: torch.Tensor
    action_probs: torch.Tensor
    key_vec: torch.Tensor
    val_vec: torch.Tensor
    predicted_actions: list[CommitAction]
    conflict_scores: list[float]


class NeuralL0ControllerHead(nn.Module):
    def __init__(self, hidden_size: int, *, key_dim: int = 64, value_dim: int = 64, mlp_dim: int = 256) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.norm = nn.LayerNorm(hidden_size)
        self.key_head = nn.Sequential(nn.Linear(hidden_size, mlp_dim), nn.SiLU(), nn.Linear(mlp_dim, key_dim))
        self.val_head = nn.Sequential(nn.Linear(hidden_size, mlp_dim), nn.SiLU(), nn.Linear(mlp_dim, value_dim))
        self.action_head = nn.Sequential(
            nn.Linear(hidden_size + value_dim + 2, mlp_dim),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(mlp_dim, 3),
        )

    def forward(
        self,
        coda_hidden: torch.Tensor,
        *,
        retrieved_val: torch.Tensor | None = None,
        retrieval_conf: torch.Tensor | None = None,
        slot_occupied: torch.Tensor | None = None,
    ) -> NeuralL0HeadOutput:
        p_dtype, device = self.norm.weight.dtype, self.norm.weight.device
        h = (coda_hidden[:, -1, :] if coda_hidden.ndim == 3 else coda_hidden).to(device=device, dtype=p_dtype)
        batch = h.shape[0]
        h_norm = self.norm(h)
        raw_key = self.key_head(h_norm).float()
        key_vec = F.normalize(raw_key - raw_key.mean(dim=-1, keepdim=True), dim=-1)
        val_vec = self.val_head(h_norm).float()

        rv = (
            torch.zeros((batch, self.value_dim), device=device, dtype=p_dtype)
            if retrieved_val is None
            else retrieved_val.to(device=device, dtype=p_dtype)
        )
        rc = (
            torch.zeros((batch, 1), device=device, dtype=p_dtype)
            if retrieval_conf is None
            else retrieval_conf.to(device=device, dtype=p_dtype).view(batch, 1)
        )
        so = (
            torch.zeros((batch, 1), device=device, dtype=p_dtype)
            if slot_occupied is None
            else slot_occupied.to(device=device, dtype=p_dtype).view(batch, 1)
        )
        action_logits = self.action_head(torch.cat([h_norm, rv, rc, so], dim=-1)).float()
        action_probs = F.softmax(action_logits, dim=-1)
        pred_ids = torch.argmax(action_probs, dim=-1).tolist()
        return NeuralL0HeadOutput(
            action_logits=action_logits,
            action_probs=action_probs,
            key_vec=key_vec,
            val_vec=val_vec,
            predicted_actions=[IDX_TO_ACTION[int(i)] for i in pred_ids],
            conflict_scores=[float(action_probs[b, 2].item()) for b in range(batch)],
        )


class L0ResidualBridge(nn.Module):
    def __init__(
        self, hidden_size: int, value_dim: int = 64, *, attn_dim: int = 128, num_relation_types: int = 8
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.value_dim = value_dim
        self.attn_dim = attn_dim
        self.h_norm = nn.LayerNorm(hidden_size)
        self.val_norm = nn.LayerNorm(value_dim)
        self.q_proj = nn.Linear(hidden_size, attn_dim, bias=False)
        self.k_proj = nn.Linear(value_dim, attn_dim, bias=False)
        self.v_proj = nn.Linear(value_dim, attn_dim, bias=False)
        self.rel_emb = nn.Embedding(num_relation_types, attn_dim)
        self.proj = nn.Linear(attn_dim, hidden_size)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        slot_values: torch.Tensor | None = None,
        slot_weights: torch.Tensor | None = None,
        relation_ids: torch.Tensor | None = None,
        retrieval_conf: float = 1.0,
    ) -> torch.Tensor:
        if slot_values is None or slot_values.shape[0] == 0:
            return hidden_states
        batch_size = hidden_states.shape[0]
        dtype, device, p_dtype = hidden_states.dtype, hidden_states.device, self.proj.weight.dtype
        sv = slot_values.unsqueeze(0).expand(batch_size, -1, -1) if slot_values.ndim == 2 else slot_values
        if relation_ids is None:
            r_ids = torch.full((batch_size, sv.shape[1]), 1, device=device, dtype=torch.long)
        elif relation_ids.ndim == 1:
            r_ids = relation_ids.to(device=device, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)
        else:
            r_ids = relation_ids.to(device=device, dtype=torch.long)

        sv_norm = self.val_norm(sv.to(device=device, dtype=p_dtype))
        rel_vec = self.rel_emb(r_ids.clamp(0, self.rel_emb.num_embeddings - 1)).to(dtype=p_dtype)
        q = self.q_proj(self.h_norm(hidden_states.to(dtype=p_dtype)))
        k = self.k_proj(sv_norm) + rel_vec
        v = self.v_proj(sv_norm) + rel_vec
        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(self.attn_dim))
        if slot_weights is not None and sv.shape[1] > 1:
            sw = slot_weights.to(device=device, dtype=p_dtype)
            w_prior = sw.unsqueeze(0).expand(batch_size, -1) if sw.ndim == 1 else sw
            scores = scores + 0.5 * torch.log(w_prior.clamp(min=1e-4)).unsqueeze(1)
        attn = F.softmax(scores.float(), dim=-1).to(dtype=p_dtype)
        delta = self.proj(torch.matmul(attn, v)).to(dtype=dtype)
        h_rms = hidden_states.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        d_rms = delta.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        delta = delta * torch.clamp((0.35 * h_rms) / d_rms, max=1.0).to(dtype=dtype)
        return hidden_states + float(retrieval_conf) * delta


# ---------------------------------------------------------------------------
# 4. ObservableRDTModel (KV Cache, OpenTelemetry Spans, Policy Governance)
# ---------------------------------------------------------------------------


class _SimpleKVCache:
    def __init__(self) -> None:
        self.key_cache: dict[int, torch.Tensor] = {}
        self.value_cache: dict[int, torch.Tensor] = {}

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx in self.key_cache:
            return int(self.key_cache[layer_idx].shape[-2])
        if self.key_cache:
            return int(next(iter(self.key_cache.values())).shape[-2])
        return 0

    def update(self, k: torch.Tensor, v: torch.Tensor, layer_idx: int, **_extra: Any) -> tuple[torch.Tensor, torch.Tensor]:
        del _extra
        if layer_idx not in self.key_cache:
            self.key_cache[layer_idx], self.value_cache[layer_idx] = k, v
        else:
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], k], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], v], dim=-2)
        return self.key_cache[layer_idx], self.value_cache[layer_idx]


class _ReadOnlyKVCacheView:
    def __init__(self, backing: Any) -> None:
        self._backing = backing

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return int(self._backing.get_seq_length(layer_idx)) if self._backing is not None else 0

    def _get_existing_kv(self, layer_idx: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if self._backing is None:
            return None, None
        layers = getattr(self._backing, "layers", None)
        if layers is not None and layer_idx < len(layers):
            keys, vals = getattr(layers[layer_idx], "keys", None), getattr(layers[layer_idx], "values", None)
            if keys is not None and vals is not None and keys.numel() > 0:
                return keys, vals
        kc, vc = getattr(self._backing, "key_cache", None), getattr(self._backing, "value_cache", None)
        if isinstance(kc, dict) and layer_idx in kc:
            return kc[layer_idx], vc[layer_idx]
        if isinstance(kc, list) and layer_idx < len(kc):
            return kc[layer_idx], vc[layer_idx]
        return None, None

    def update(self, k: torch.Tensor, v: torch.Tensor, layer_idx: int, **_extra: Any) -> tuple[torch.Tensor, torch.Tensor]:
        del _extra
        pk, pv = self._get_existing_kv(layer_idx)
        return (k, v) if (pk is None or pv is None) else (torch.cat([pk, k], dim=-2), torch.cat([pv, v], dim=-2))


@dataclass
class ObservableRDTConfig:
    prelude_end: int = 12
    loop_end: int = 24
    max_loops: int = 6
    min_loops_inference: int = 1
    decode_max_loops: int = 1
    kv_commit_mode: str = "entropy_gated_decode"
    entropy_decode_threshold: float = 0.65
    entropy_decode_loops: int = 3
    prior_halt_prob: float = 0.22
    halt_init_bias: float = -2.0
    inference_halt_threshold: float = 0.65
    inference_cosine_halt_threshold: float = 0.994
    adaptive_entropy_guard_threshold: float | None = 0.80
    use_walsh_hadamard_damping: bool = True
    use_neuromodulation: bool = True
    use_contractive_refiner: bool = True
    thought_interpreter_mode: ThoughtInterpreterMode = ThoughtInterpreterMode.OFF


@dataclass
class ObservableRDTOutput:
    logits: torch.Tensor
    past_key_values: Any = None
    trace_id: str = ""
    spans: list[LoopSpan] = field(default_factory=list)
    loops_executed: int = 1
    policy_decision: PolicyDecision = PolicyDecision.CONTINUE
    thought_output: ThoughtInterpreterOutput | None = None
    l0_commit_decisions: list[CommitDecision] = field(default_factory=list)
    last_conflict_friction: float = 0.0
    loop_states: list[torch.Tensor] = field(default_factory=list)


def _find_core_backbone(model: nn.Module) -> nn.Module:
    if hasattr(model, "layers") and isinstance(model.layers, nn.ModuleList):
        return model
    if hasattr(model, "model") and model.model is not model:
        return _find_core_backbone(model.model)
    if hasattr(model, "base_model") and model.base_model is not model:
        return _find_core_backbone(model.base_model)
    raise ValueError("Could not locate Transformer backbone containing `.layers` ModuleList")


def _find_lm_head(model: nn.Module) -> nn.Module | None:
    if hasattr(model, "lm_head") and model.lm_head is not None:
        return model.lm_head
    if hasattr(model, "base_model") and model.base_model is not model:
        return _find_lm_head(model.base_model)
    return None


class ObservableRDTModel(nn.Module):
    """Standalone Glass-Box Recurrent-Depth Transformer with OpenTelemetry-style spans & governance hooks."""

    def __init__(
        self,
        base_model: nn.Module,
        config: ObservableRDTConfig,
        *,
        thought_interpreter: SimCoTSubspaceInterpreter | None = None,
        l0_memory: L0SessionOntology | None = None,
        l0_controller: NeuralL0ControllerHead | None = None,
        l0_bridge: L0ResidualBridge | None = None,
        tracer: LoopTracer | None = None,
        audit_trigger_config: AuditTriggerConfig | None = None,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.core_model = _find_core_backbone(base_model)
        self.lm_head = _find_lm_head(base_model)
        self.model_config = getattr(base_model, "config", None)
        self.rdt_config = config
        self.audit_trigger_config = audit_trigger_config or AuditTriggerConfig()
        self.tracer = tracer or LoopTracer(exporters=[InMemoryTraceExporter()])

        total_layers = len(self.core_model.layers)
        self.prelude_range = slice(0, config.prelude_end)
        self.loop_range = slice(config.prelude_end, config.loop_end)
        self.coda_range = slice(config.loop_end, total_layers)

        hidden_size = int(getattr(self.model_config, "hidden_size", self.core_model.embed_tokens.embedding_dim))
        self.hidden_size = hidden_size

        self.damper = (
            WalshHadamardLoopDamper(hidden_size=hidden_size, max_loops=max(config.max_loops, 8))
            if config.use_walsh_hadamard_damping
            else None
        )
        self.neuromodulator = (
            NeuromodulatoryController(hidden_size=hidden_size, max_loops=max(config.max_loops, 8))
            if config.use_neuromodulation
            else None
        )
        self.refiner = (
            ContractiveLoopRefiner(max_loops=max(config.max_loops, 8)) if config.use_contractive_refiner else None
        )
        self.halt_head = PonderNetHaltHead(
            hidden_size=hidden_size,
            prior_halt_prob=config.prior_halt_prob,
            init_bias=config.halt_init_bias,
        )
        base_param = next(self.core_model.parameters(), None)
        if base_param is not None and base_param.device.type != "meta":
            b_dev, b_dtype = base_param.device, base_param.dtype
            for mod in (self.damper, self.neuromodulator, self.refiner, self.halt_head):
                if mod is not None:
                    mod.to(device=b_dev, dtype=b_dtype)

        self.thought_interpreter = thought_interpreter
        self.l0_memory = l0_memory
        self.l0_controller = l0_controller
        self.l0_bridge = l0_bridge

        sample_params = inspect.signature(self.core_model.layers[0].forward).parameters
        self._cache_kwarg = (
            "cache"
            if "cache" in sample_params
            else ("past_key_values" if "past_key_values" in sample_params else "past_key_value")
        )
        self._accepts_cache_position = "cache_position" in sample_params
        self._accepts_position_embeddings = "position_embeddings" in sample_params
        self._is_hf_model = hasattr(self.base_model, "generation_config")

    def _build_causal_mask(
        self,
        *,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None,
        cache_position: torch.Tensor,
        past_key_values: Any,
        position_ids: torch.Tensor,
    ) -> torch.Tensor | None:
        if not self._is_hf_model or _hf_create_causal_mask is None or self.model_config is None:
            return attention_mask
        mask_sig = inspect.signature(_hf_create_causal_mask).parameters
        mk: dict[str, Any] = {}
        if "config" in mask_sig:
            mk["config"] = self.model_config
        if "input_embeds" in mask_sig:
            mk["input_embeds"] = inputs_embeds
        elif "inputs_embeds" in mask_sig:
            mk["inputs_embeds"] = inputs_embeds
        if "attention_mask" in mask_sig:
            mk["attention_mask"] = attention_mask
        if "position_ids" in mask_sig:
            mk["position_ids"] = position_ids
        if "cache_position" in mask_sig:
            mk["cache_position"] = cache_position
        if "cache" in mask_sig:
            mk["cache"] = past_key_values
        elif "past_key_values" in mask_sig:
            mk["past_key_values"] = past_key_values
        return _hf_create_causal_mask(**mk)

    def _run_layer(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        past_key_values: Any,
        cache_position: torch.Tensor | None,
        use_cache: bool,
    ) -> torch.Tensor:
        kwargs: dict[str, Any] = {
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "use_cache": use_cache,
            self._cache_kwarg: past_key_values if (use_cache or isinstance(past_key_values, _ReadOnlyKVCacheView)) else None,
        }
        if self._accepts_cache_position and cache_position is not None:
            kwargs["cache_position"] = cache_position
        if position_embeddings is not None and self._accepts_position_embeddings:
            kwargs["position_embeddings"] = position_embeddings
        out = layer(hidden_states, **kwargs)
        return out[0] if isinstance(out, tuple) else out

    def _coda_readout(
        self,
        hidden_states: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        cache_position: torch.Tensor | None,
    ) -> torch.Tensor:
        hs = hidden_states
        for layer in self.core_model.layers[self.coda_range]:
            hs = self._run_layer(
                layer,
                hs,
                attention_mask=attention_mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
                past_key_values=None,
                cache_position=cache_position,
                use_cache=False,
            )
        hs = self.core_model.norm(hs)
        return self.lm_head(hs) if self.lm_head is not None else hs

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        *,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Any = None,
        position_ids: torch.LongTensor | None = None,
        use_cache: bool = False,
        max_loops_override: int | None = None,
        adaptive_halting: bool = True,
        return_loop_states: bool = False,
        thought_mode: ThoughtInterpreterMode | None = None,
        tokenizer: Any | None = None,
        router_entropy: float = 0.0,
        use_live_l0: bool = True,
        commit_l0_state: bool = False,
        l0_slot_hint: str | None = None,
        l0_relation_type: RelationType = RelationType.HAS_STATE,
        l0_derived_from: tuple[str, ...] = (),
        l0_value_text: str | None = None,
        emit_trace: bool = True,
    ) -> ObservableRDTOutput:
        trace_id = self.tracer.new_trace_id()
        spans: list[LoopSpan] = []
        root_span = self.tracer.start_span(
            "loop.inference",
            trace_id=trace_id,
            attributes={
                "loop.seq_len": int(input_ids.shape[1]),
                "loop.adaptive_halting": bool(adaptive_halting),
                "loop.prelude_end": self.rdt_config.prelude_end,
                "loop.loop_end": self.rdt_config.loop_end,
            },
        )

        inputs_embeds = self.core_model.embed_tokens(input_ids)
        batch_size, seq_len, _ = inputs_embeds.shape
        device = inputs_embeds.device

        if use_cache and past_key_values is None:
            past_key_values = _HFDynamicCache() if (_HFDynamicCache is not None and self._is_hf_model) else _SimpleKVCache()

        past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
        cache_position = torch.arange(past_seen, past_seen + seq_len, device=device, dtype=torch.long)
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0).expand(batch_size, -1)

        causal_mask = self._build_causal_mask(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=past_key_values if use_cache else None,
            position_ids=position_ids,
        )
        position_embeddings = (
            self.core_model.rotary_emb(inputs_embeds, position_ids)
            if hasattr(self.core_model, "rotary_emb") and self.core_model.rotary_emb is not None
            else None
        )

        # 1. Prelude
        prelude_span = self.tracer.start_span("loop.prelude", trace_id=trace_id, parent_span_id=root_span.span_id)
        hidden_states = inputs_embeds
        for layer in self.core_model.layers[self.prelude_range]:
            hidden_states = self._run_layer(
                layer,
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
                past_key_values=past_key_values,
                cache_position=cache_position,
                use_cache=use_cache,
            )
        prelude_span.set_attribute("loop.prelude.rms", round(float(compute_rms(hidden_states).mean().item()), 5))
        prelude_span.finish()
        spans.append(prelude_span)

        is_prefill = seq_len > 1 or past_seen == 0
        if max_loops_override is not None:
            active_max_loops = max(1, int(max_loops_override))
        elif is_prefill:
            active_max_loops = self.rdt_config.max_loops
        else:
            active_max_loops = self.rdt_config.decode_max_loops

        direct_single_commit = use_cache and (active_max_loops == 1)
        read_only_cache = (
            _ReadOnlyKVCacheView(past_key_values)
            if (use_cache and past_key_values is not None and not direct_single_commit)
            else None
        )

        prelude_state = hidden_states
        prelude_rms = compute_rms(prelude_state)
        ref_rms: torch.Tensor | None = None
        loop0_state_in = hidden_states

        l0_active = use_live_l0 and (self.l0_memory is not None) and (self.l0_controller is not None)
        l0_ret_val: torch.Tensor | None = None
        l0_ret_conf, l0_occupied = 0.0, 0.0
        l0_top_slot = None
        l0_slot_vals = l0_slot_weights = l0_slot_rel_ids = None
        if l0_active:
            assert self.l0_memory is not None and self.l0_controller is not None
            self.l0_memory.begin_loop_pass()
            if self.l0_memory.num_slots > 0:
                q_out = self.l0_controller(prelude_state)
                sv, sw, sr, sobjs = self.l0_memory.retrieve_multi_slot_tensors(q_out.key_vec[0].detach().cpu())
                if sobjs:
                    l0_slot_vals, l0_slot_weights, l0_slot_rel_ids = sv.to(device), sw.to(device), sr.to(device)
                    top_idx = int(torch.argmax(sw).item())
                    l0_top_slot = sobjs[top_idx]
                    l0_ret_conf = float(sw[top_idx].item())
                    l0_ret_val = torch.matmul(sw, sv).unsqueeze(0).expand(batch_size, -1).to(device)
                    top_raw_cos = self.l0_memory.max_raw_cosine(q_out.key_vec[0].detach().cpu())
                    l0_occupied = 1.0 if (l0_ret_conf >= 0.45 and top_raw_cos >= 0.55) else 0.0
                else:
                    l0_ret_val = torch.zeros((batch_size, self.l0_controller.value_dim), device=device)
            else:
                l0_ret_val = torch.zeros((batch_size, self.l0_controller.value_dim), device=device)

        # 2. Recurrent Depth Loops with Live OpenTelemetry Spans & Policy Hooks
        loop_states: list[torch.Tensor] = []
        hazards: list[torch.Tensor] = []
        deltas: list[torch.Tensor] = []
        cum_halt = torch.zeros((batch_size, seq_len), device=device, dtype=hidden_states.dtype)
        prev_state: torch.Tensor | None = None
        state_before_final = hidden_states
        loop_conflict_friction = 0.0
        policy_decision = PolicyDecision.CONTINUE
        policy_force_audit = False

        for loop_idx in range(active_max_loops):
            loop_span = self.tracer.start_span(
                f"loop.step[{loop_idx}]",
                trace_id=trace_id,
                parent_span_id=root_span.span_id,
                attributes={"loop.index": loop_idx, "loop.max_loops": active_max_loops},
            )
            state_in = hidden_states
            if loop_idx > 0 and self.refiner is not None:
                state_in = self.refiner.anchor_input(state_in, prelude_state, prelude_rms)
            if l0_active and self.l0_bridge is not None and l0_slot_vals is not None and l0_slot_vals.shape[0] > 0:
                state_in = self.l0_bridge(
                    state_in,
                    retrieval_conf=max(l0_ret_conf, 0.25),
                    slot_values=l0_slot_vals,
                    slot_weights=l0_slot_weights,
                    relation_ids=l0_slot_rel_ids,
                )
            if self.damper is not None:
                state_in = self.damper(state_in, loop_idx)
            if self.neuromodulator is not None:
                state_in = self.neuromodulator(
                    state_in,
                    loop_idx=loop_idx,
                    max_loops=active_max_loops,
                    router_entropy=router_entropy,
                    conflict_friction=loop_conflict_friction,
                )

            if loop_idx == 0:
                loop0_state_in = state_in
            state_before_final = state_in
            hs = state_in
            for layer in self.core_model.layers[self.loop_range]:
                hs = self._run_layer(
                    layer,
                    hs,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                    past_key_values=past_key_values if direct_single_commit else read_only_cache,
                    cache_position=cache_position,
                    use_cache=direct_single_commit,
                )

            if loop_idx == 0:
                hidden_states = hs
                ref_rms = compute_rms(hs)
            elif self.refiner is not None and ref_rms is not None:
                hidden_states = self.refiner.update_state(hidden_states, hs, ref_rms, loop_idx)
            else:
                hidden_states = hs

            loop_states.append(hidden_states)
            lam_r = self.halt_head.hazard(hidden_states)
            hazards.append(lam_r)
            cum_halt = cum_halt + (1.0 - cum_halt) * lam_r

            # Compute per-loop dynamical telemetry
            norm_growth = 1.0
            contraction_ratio = 0.0
            osc_idx = 0.0
            if prev_state is not None:
                p_f, c_f = prev_state.float(), hidden_states.float()
                norm_growth = float((c_f.norm(dim=-1).mean() / p_f.norm(dim=-1).mean().clamp(min=1e-6)).item())
                cur_delta = c_f - p_f
                if deltas:
                    d_prev = deltas[-1]
                    contraction_ratio = float(
                        (cur_delta.norm(dim=-1).mean() / d_prev.norm(dim=-1).mean().clamp(min=1e-6)).item()
                    )
                    cos_d = float(F.cosine_similarity(d_prev, cur_delta, dim=-1).mean().item())
                    osc_idx = max(0.0, -cos_d)
                deltas.append(cur_delta)

            # Mid-loop L0 contradiction friction check
            if l0_active and self.l0_controller is not None and l0_slot_vals is not None and l0_slot_vals.shape[0] > 0:
                conf_mid = torch.full((batch_size, 1), l0_ret_conf, device=device)
                occ_mid = torch.full((batch_size, 1), l0_occupied, device=device)
                mid_out = self.l0_controller(
                    hidden_states,
                    retrieved_val=l0_ret_val,
                    retrieval_conf=conf_mid,
                    slot_occupied=occ_mid,
                )
                loop_conflict_friction = float(mid_out.action_probs[:, 2].mean().item())

            loop_span.set_attribute("loop.norm_growth", round(norm_growth, 5))
            loop_span.set_attribute("loop.contraction_ratio", round(contraction_ratio, 5))
            loop_span.set_attribute("loop.oscillation_index", round(osc_idx, 5))
            loop_span.set_attribute("loop.halt_hazard", round(float(lam_r.mean().item()), 5))
            loop_span.set_attribute("loop.cum_halt", round(float(cum_halt.mean().item()), 5))
            loop_span.set_attribute(
                "l0.active_slots", int(self.l0_memory.num_slots) if l0_active and self.l0_memory else 0
            )
            loop_span.set_attribute("l0.conflict_friction", round(loop_conflict_friction, 5))
            loop_span.set_attribute("loop.router_entropy", round(float(router_entropy), 5))

            step_policy = self.tracer.evaluate_policy(loop_span)
            if step_policy == PolicyDecision.CONFLICT_HALT:
                policy_decision = PolicyDecision.CONFLICT_HALT
                policy_force_audit = True
            elif step_policy == PolicyDecision.TRIGGER_AUDIT:
                if policy_decision != PolicyDecision.CONFLICT_HALT:
                    policy_decision = PolicyDecision.TRIGGER_AUDIT
                policy_force_audit = True
            elif step_policy == PolicyDecision.EXTEND_LOOP and policy_decision == PolicyDecision.CONTINUE:
                policy_decision = PolicyDecision.EXTEND_LOOP

            should_break = False
            if step_policy == PolicyDecision.CONFLICT_HALT:
                should_break = True
            elif (
                adaptive_halting
                and step_policy != PolicyDecision.EXTEND_LOOP
                and (loop_idx + 1) >= self.rdt_config.min_loops_inference
            ):
                cos_halted = (
                    prev_state is not None
                    and F.cosine_similarity(prev_state, hidden_states, dim=-1).mean().item()
                    >= self.rdt_config.inference_cosine_halt_threshold
                )
                if cum_halt.mean().item() >= self.rdt_config.inference_halt_threshold or cos_halted:
                    ent_guard = self.rdt_config.adaptive_entropy_guard_threshold
                    if ent_guard is not None and (loop_idx + 1) < active_max_loops and self.lm_head is not None:
                        p_pos = position_ids[:, -1:]
                        p_cpos = cache_position[-1:] if cache_position is not None else None
                        p_emb = (
                            (position_embeddings[0][:, -1:, :], position_embeddings[1][:, -1:, :])
                            if position_embeddings is not None
                            else None
                        )
                        p_logits = self._coda_readout(
                            hidden_states[:, -1:, :],
                            attention_mask=None,
                            position_ids=p_pos,
                            position_embeddings=p_emb,
                            cache_position=p_cpos,
                        )
                        probs = F.softmax(p_logits[:, -1, :].float(), dim=-1)
                        probe_ent = float(-(probs * probs.clamp(min=1e-9).log()).sum(dim=-1).mean().item())
                        loop_span.set_attribute("loop.logit_entropy", round(probe_ent, 5))
                        if probe_ent < ent_guard:
                            should_break = True
                    else:
                        should_break = True

            loop_span.finish("ERROR" if step_policy == PolicyDecision.CONFLICT_HALT else "OK")
            spans.append(loop_span)
            prev_state = hidden_states
            if should_break:
                break

        converged_state = loop_states[-1]

        # 3. Coda-Boundary Autonomous L0 Commit
        l0_decisions: list[CommitDecision] = []
        l0_superseded = 0
        if l0_active:
            assert self.l0_memory is not None and self.l0_controller is not None
            conf_t = torch.full((batch_size, 1), l0_ret_conf, device=device)
            occ_t = torch.full((batch_size, 1), l0_occupied, device=device)
            l0_head_out = self.l0_controller(
                converged_state,
                retrieved_val=l0_ret_val,
                retrieval_conf=conf_t,
                slot_occupied=occ_t,
            )
            if commit_l0_state:
                slot_key = (
                    l0_slot_hint
                    if l0_slot_hint is not None
                    else (
                        l0_top_slot.entity_key
                        if (l0_top_slot is not None and l0_ret_conf >= 0.60)
                        else f"slot_{self.l0_memory.num_slots:03d}"
                    )
                )
                self.l0_memory.propose_write(
                    slot_key,
                    l0_relation_type,
                    l0_head_out.key_vec[0].detach().cpu(),
                    l0_head_out.val_vec[0].detach().cpu(),
                    value_text=l0_value_text or f"neural_v{self.l0_memory.num_slots}",
                    conflict_score=l0_head_out.conflict_scores[0],
                    derived_from=l0_derived_from,
                )
            l0_decisions, l0_superseded = self.l0_memory.commit_coda_scratchpad(router_entropy=router_entropy)

        # 4. Coda-Only Persistent KV Commit
        if use_cache and past_key_values is not None and not direct_single_commit:
            commit_hs = state_before_final if self.rdt_config.kv_commit_mode == "converged_final" else loop0_state_in
            for layer in self.core_model.layers[self.loop_range]:
                commit_hs = self._run_layer(
                    layer,
                    commit_hs,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                    past_key_values=past_key_values,
                    cache_position=cache_position,
                    use_cache=True,
                )

        # 5. Coda + ThoughtInterpreter Probe
        coda_span = self.tracer.start_span("loop.coda", trace_id=trace_id, parent_span_id=root_span.span_id)
        coda_hs = converged_state
        for layer in self.core_model.layers[self.coda_range]:
            coda_hs = self._run_layer(
                layer,
                coda_hs,
                attention_mask=causal_mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
                past_key_values=past_key_values,
                cache_position=cache_position,
                use_cache=use_cache,
            )
        logits = (
            self.lm_head(self.core_model.norm(coda_hs)) if self.lm_head is not None else self.core_model.norm(coda_hs)
        )

        active_mode = thought_mode or self.rdt_config.thought_interpreter_mode
        thought_out: ThoughtInterpreterOutput | None = None
        if self.thought_interpreter is not None and (active_mode != ThoughtInterpreterMode.OFF or policy_force_audit):
            last_cr = float(spans[-1].attributes.get("loop.contraction_ratio", 0.0)) if spans else 0.0
            last_osc = float(spans[-1].attributes.get("loop.oscillation_index", 0.0)) if spans else 0.0
            thought_out = self.thought_interpreter.probe(
                loop_states,
                mode=active_mode,
                tokenizer=tokenizer,
                force_trigger=policy_force_audit,
                trigger_config=self.audit_trigger_config,
                router_entropy=router_entropy,
                harmonic_oscillation=last_osc,
                last_contraction_ratio=last_cr,
            )

        coda_span.set_attribute("thought.mode", str(active_mode.value))
        coda_span.set_attribute("thought.active", bool(thought_out and thought_out.active))
        if thought_out and thought_out.active:
            coda_span.set_attribute("thought.per_loop_top_tokens", thought_out.per_loop_top_tokens)
        coda_span.set_attribute("l0.commit_actions", [d.action.value for d in l0_decisions])
        coda_span.set_attribute("l0.superseded_count", int(l0_superseded))
        coda_span.finish()
        spans.append(coda_span)

        root_span.set_attribute("loop.loops_executed", len(loop_states))
        root_span.set_attribute("loop.policy_decision", str(policy_decision.value))
        root_span.set_attribute("l0.conflict_friction", round(loop_conflict_friction, 5))
        root_span.finish("ERROR" if policy_decision == PolicyDecision.CONFLICT_HALT else "OK")
        spans.insert(0, root_span)

        if emit_trace:
            self.tracer.export_trace(spans)

        return ObservableRDTOutput(
            logits=logits,
            past_key_values=past_key_values if use_cache else None,
            trace_id=trace_id,
            spans=spans,
            loops_executed=len(loop_states),
            policy_decision=policy_decision,
            thought_output=thought_out,
            l0_commit_decisions=l0_decisions,
            last_conflict_friction=loop_conflict_friction,
            loop_states=loop_states if return_loop_states else [],
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.LongTensor,
        *,
        max_new_tokens: int = 128,
        eos_token_id: int | None = None,
        temperature: float = 0.0,
        repetition_penalty: float = 1.0,
        fast_1loop_decode: bool = False,
        max_loops_override: int | None = None,
        adaptive_halting: bool = True,
        thought_mode: ThoughtInterpreterMode = ThoughtInterpreterMode.OFF,
        tokenizer: Any | None = None,
        use_live_l0: bool = True,
        commit_l0_on_prefill: bool = False,
        l0_slot_hint: str | None = None,
        l0_relation_type: RelationType = RelationType.HAS_STATE,
        l0_derived_from: tuple[str, ...] = (),
        l0_value_text: str | None = None,
    ) -> tuple[torch.LongTensor, ObservableRDTOutput]:
        """Autoregressive generation emitting full OTel spans on prefill and optional entropy-gated decode."""
        self.eval()
        generated = input_ids.clone()
        past_kv = None
        cur_input = generated
        prev_entropy = 0.0
        prefill_out: ObservableRDTOutput | None = None

        for step_idx in range(max_new_tokens):
            if step_idx == 0:
                step_override = max_loops_override
                step_adaptive = adaptive_halting
            elif (
                not fast_1loop_decode
                and self.rdt_config.kv_commit_mode == "entropy_gated_decode"
                and (max_loops_override is None or max_loops_override > 1)
            ):
                step_override = (
                    self.rdt_config.entropy_decode_loops
                    if prev_entropy >= self.rdt_config.entropy_decode_threshold
                    else 1
                )
                step_adaptive = False
            else:
                step_override = 1
                step_adaptive = False

            out = self.forward(
                input_ids=cur_input,
                past_key_values=past_kv,
                use_cache=True,
                max_loops_override=step_override,
                adaptive_halting=step_adaptive,
                thought_mode=thought_mode if step_idx == 0 else ThoughtInterpreterMode.OFF,
                tokenizer=tokenizer,
                router_entropy=prev_entropy,
                use_live_l0=use_live_l0,
                commit_l0_state=(commit_l0_on_prefill and step_idx == 0),
                l0_slot_hint=l0_slot_hint,
                l0_relation_type=l0_relation_type,
                l0_derived_from=l0_derived_from,
                l0_value_text=l0_value_text,
                emit_trace=(step_idx == 0),
            )
            if step_idx == 0:
                prefill_out = out
            past_kv = out.past_key_values
            next_logits = out.logits[:, -1, :].clone()
            if repetition_penalty > 1.0:
                for b_i in range(next_logits.shape[0]):
                    seen = torch.unique(generated[b_i])
                    scores = next_logits[b_i, seen]
                    next_logits[b_i, seen] = torch.where(
                        scores < 0, scores * repetition_penalty, scores / repetition_penalty
                    )
            probs_ent = F.softmax(next_logits.float(), dim=-1)
            prev_entropy = float(-(probs_ent * probs_ent.clamp(min=1e-9).log()).sum(dim=-1).mean().item())
            if temperature > 0.0:
                next_token = torch.multinomial(F.softmax(next_logits / temperature, dim=-1), num_samples=1)
            else:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)
            if eos_token_id is not None and bool((next_token == eos_token_id).all().item()):
                break
            cur_input = next_token

        assert prefill_out is not None
        return generated, prefill_out

    @torch.no_grad()
    def audit_causal_faithfulness(
        self,
        input_ids: torch.LongTensor,
        *,
        max_loops: int = 3,
        perturbation_scale: float = 0.5,
        faithfulness_threshold: float = 0.05,
        audit_all_loops: bool = False,
        seed: int = 42,
    ) -> CausalFaithfulnessReport | MultiLoopFaithfulnessReport:
        """Run a live causal interchange intervention audit (final loop or all loops + orthogonal baseline)."""
        if self.thought_interpreter is None:
            raise ValueError("No SimCoTSubspaceInterpreter attached to this ObservableRDTModel.")
        out = self.forward(
            input_ids,
            max_loops_override=max_loops,
            adaptive_halting=False,
            return_loop_states=True,
            thought_mode=ThoughtInterpreterMode.SHADOW_PROBE,
            emit_trace=False,
        )
        seq_len = input_ids.shape[1]
        pos_ids = (
            torch.arange(seq_len, device=input_ids.device, dtype=torch.long)
            .unsqueeze(0)
            .expand(input_ids.shape[0], -1)
        )
        pos_emb = (
            self.core_model.rotary_emb(self.core_model.embed_tokens(input_ids), pos_ids)
            if hasattr(self.core_model, "rotary_emb") and self.core_model.rotary_emb is not None
            else None
        )

        def _downstream(h: torch.Tensor) -> torch.Tensor:
            return self._coda_readout(
                h,
                attention_mask=None,
                position_ids=pos_ids,
                position_embeddings=pos_emb,
                cache_position=pos_ids[0],
            )

        if not audit_all_loops:
            return measure_causal_faithfulness(
                self.thought_interpreter,
                out.loop_states[-1],
                loop_idx=len(out.loop_states) - 1,
                downstream_logits_fn=_downstream,
                perturbation_scale=perturbation_scale,
                faithfulness_threshold=faithfulness_threshold,
                seed=seed,
            )

        reports = [
            measure_causal_faithfulness(
                self.thought_interpreter,
                st,
                loop_idx=idx,
                downstream_logits_fn=_downstream,
                perturbation_scale=perturbation_scale,
                faithfulness_threshold=faithfulness_threshold,
                seed=seed + idx,
            )
            for idx, st in enumerate(out.loop_states)
        ]
        mean_r = sum(r.faithfulness_ratio for r in reports) / max(1, len(reports))
        min_r = min(r.faithfulness_ratio for r in reports)
        mean_c = sum(r.causal_coupling_score for r in reports) / max(1, len(reports))
        mean_s = sum(r.subspace_specificity_ratio for r in reports) / max(1, len(reports))
        return MultiLoopFaithfulnessReport(
            per_loop=reports,
            mean_faithfulness_ratio=float(mean_r),
            min_faithfulness_ratio=float(min_r),
            mean_causal_coupling=float(mean_c),
            mean_subspace_specificity=float(mean_s),
            all_faithful=all(r.is_faithful for r in reports),
        )

    @torch.no_grad()
    def audit_nullspace_scrubbing(
        self,
        input_ids: torch.LongTensor,
        *,
        max_loops: int = 3,
        sigma: float = 0.15,
        num_trials: int = 3,
        min_interp_kl: float = 1e-3,
        max_nullspace_ratio: float = 2.0,
        min_top1_preserved: float = 0.0,
        seed: int = 42,
    ) -> NullSpaceScrubbingReport:
        """Run an Active Randomized Orthogonal-Complement Scrubbing audit across all loop states."""
        if self.thought_interpreter is None:
            raise ValueError("No SimCoTSubspaceInterpreter attached to this ObservableRDTModel.")
        out = self.forward(
            input_ids,
            max_loops_override=max_loops,
            adaptive_halting=False,
            return_loop_states=True,
            thought_mode=ThoughtInterpreterMode.OFF,
            emit_trace=False,
        )
        seq_len = input_ids.shape[1]
        pos_ids = (
            torch.arange(seq_len, device=input_ids.device, dtype=torch.long)
            .unsqueeze(0)
            .expand(input_ids.shape[0], -1)
        )
        pos_emb = (
            self.core_model.rotary_emb(self.core_model.embed_tokens(input_ids), pos_ids)
            if hasattr(self.core_model, "rotary_emb") and self.core_model.rotary_emb is not None
            else None
        )

        def _downstream(h: torch.Tensor) -> torch.Tensor:
            return self._coda_readout(
                h,
                attention_mask=None,
                position_ids=pos_ids,
                position_embeddings=pos_emb,
                cache_position=pos_ids[0],
            )

        return measure_nullspace_scrubbing(
            self.thought_interpreter,
            out.loop_states,
            downstream_logits_fn=_downstream,
            sigma=sigma,
            num_trials=num_trials,
            min_interp_kl=min_interp_kl,
            max_nullspace_ratio=max_nullspace_ratio,
            min_top1_preserved=min_top1_preserved,
            seed=seed,
        )


@torch.no_grad()
def _replay_sparse_patch(model: nn.Module, patch_path: Path) -> int:
    payload = torch.load(patch_path, map_location="cpu", weights_only=False)
    named = dict(model.named_parameters())
    applied = 0

    def _find_param(raw_name: str) -> nn.Parameter | None:
        if raw_name in named:
            return named[raw_name]
        cands = [raw_name]
        if raw_name.startswith("base_model."):
            cands.append(raw_name[len("base_model.") :])
        if ".base_layer.weight" in raw_name:
            cands.append(raw_name.replace(".base_layer.weight", ".weight"))
        suffix = raw_name.split("layers.")[-1] if "layers." in raw_name else raw_name
        suffix_alt = suffix.replace(".base_layer.weight", ".weight")
        for c in cands:
            if c in named:
                return named[c]
        for pname, p in named.items():
            if pname.endswith((suffix, suffix_alt)):
                return p
        return None

    for raw_name, srec in payload.get("sparse_deltas", {}).items():
        param = _find_param(raw_name)
        if param is None:
            raise KeyError(f"Patch target '{raw_name}' not found")
        idx = srec["indices"].long()
        vals = srec["values"].to(device=param.device, dtype=param.dtype)
        if idx.numel() > 0:
            if idx.shape[1] == 2:
                param.data[idx[:, 0], idx[:, 1]] += vals
            elif idx.shape[1] == 1:
                param.data[idx[:, 0]] += vals
            else:
                param.data[tuple(idx.T)] += vals
        applied += 1
    return applied


def load_rdt_model(
    model_path_or_repo: str | Path,
    *,
    base_model: nn.Module | None = None,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
    tracer: LoopTracer | None = None,
    attach_live_l0: bool = True,
    merge_lora_on_load: bool = True,
) -> ObservableRDTModel:
    """Load an ObservableRDTModel from a local directory or HuggingFace Hub repo ID."""
    p = Path(model_path_or_repo)
    if not p.is_dir():
        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

        p = Path(snapshot_download(repo_id=str(model_path_or_repo)))

    cfg_file = p / "rdt_config.json"
    if not cfg_file.is_file():
        alt = sorted(p.glob("*_config.json"))
        if not alt:
            raise FileNotFoundError(f"No rdt_config.json manifest found in {p}")
        cfg_file = alt[0]
    manifest = json.loads(cfg_file.read_text(encoding="utf-8"))

    if base_model is None:
        from transformers import AutoModelForCausalLM  # type: ignore[import-not-found]

        load_dtype = dtype or (torch.bfloat16 if str(device).startswith("cuda") else torch.float32)
        is_merged_local = (p / "config.json").is_file() and (
            any(p.glob("*.safetensors")) or (p / "pytorch_model.bin").is_file()
        )
        src_id = str(p) if is_merged_local else manifest["base_model_id"]
        base_model = AutoModelForCausalLM.from_pretrained(src_id, dtype=load_dtype, device_map=str(device))

    base_adapters_dir = p / "base_adapters"
    if base_adapters_dir.is_dir():
        from peft import PeftModel  # type: ignore[import-not-found]

        for sub in sorted(x for x in base_adapters_dir.iterdir() if x.is_dir()):
            base_model = PeftModel.from_pretrained(base_model, sub).merge_and_unload()

    patch_dir = p / "overseer_patches"
    for pname in manifest.get("overseer_patches", []):
        pp = patch_dir / pname
        if pp.is_file():
            _replay_sparse_patch(base_model, pp)

    if manifest.get("has_lora_adapter") and (p / "lora_adapter").is_dir():
        from peft import PeftModel  # type: ignore[import-not-found]

        base_model = PeftModel.from_pretrained(base_model, p / "lora_adapter")
        if merge_lora_on_load:
            base_model = base_model.merge_and_unload()

    rdt_raw = dict(manifest["rdt_config"])
    valid_fields = set(ObservableRDTConfig.__dataclass_fields__.keys())
    filtered = {k: v for k, v in rdt_raw.items() if k in valid_fields}
    mode_str = str(filtered.get("thought_interpreter_mode", "off"))
    if mode_str not in ("off", "shadow_probe", "audit_on_trigger"):
        mode_str = "off"
    filtered["thought_interpreter_mode"] = ThoughtInterpreterMode(mode_str)
    rdt_cfg = ObservableRDTConfig(**filtered)

    target_dtype = dtype or next(base_model.parameters()).dtype
    simcot = None
    sc_meta = manifest.get("thought_interpreter")
    if isinstance(sc_meta, dict) and sc_meta.get("type") == "SimCoTSubspaceInterpreter":
        simcot = SimCoTSubspaceInterpreter(
            hidden_size=int(sc_meta["hidden_size"]),
            vocab_size=int(sc_meta["vocab_size"]),
            subspace_rank=int(sc_meta["subspace_rank"]),
            decoder_dim=int(sc_meta["decoder_dim"]),
            max_loops=int(sc_meta["max_loops"]),
        ).to(device=device, dtype=target_dtype)

    l0_mem = l0_ctrl = l0_bridge = None
    l0_meta = manifest.get("l0_modules")
    if isinstance(l0_meta, dict) and (p / "l0_bridge_and_controller.pt").is_file():
        l0_payload = torch.load(p / "l0_bridge_and_controller.pt", map_location="cpu", weights_only=False)
        if "l0_controller" in l0_payload:
            l0_ctrl = NeuralL0ControllerHead(
                hidden_size=int(manifest["hidden_size"]),
                key_dim=int(l0_meta.get("key_dim", 64)),
                value_dim=int(l0_meta.get("value_dim", 64)),
                mlp_dim=int(l0_meta.get("mlp_dim", 256)),
            ).to(device=device, dtype=target_dtype)
            l0_ctrl.load_state_dict(l0_payload["l0_controller"])
        if "l0_bridge" in l0_payload:
            l0_bridge = L0ResidualBridge(
                hidden_size=int(manifest["hidden_size"]),
                value_dim=int(l0_meta.get("bridge_value_dim", 64)),
                attn_dim=int(l0_meta.get("bridge_attn_dim", 128)),
            ).to(device=device, dtype=target_dtype)
            l0_bridge.load_state_dict(l0_payload["l0_bridge"])
        if attach_live_l0 and l0_ctrl is not None:
            l0_mem = L0SessionOntology(key_dim=l0_ctrl.key_dim, value_dim=l0_ctrl.value_dim)

    model = ObservableRDTModel(
        base_model=base_model,
        config=rdt_cfg,
        thought_interpreter=simcot,
        l0_memory=l0_mem,
        l0_controller=l0_ctrl,
        l0_bridge=l0_bridge,
        tracer=tracer,
    )

    loop_payload = torch.load(p / "loop_modules.pt", map_location="cpu", weights_only=False)
    model.halt_head.load_state_dict(loop_payload["halt_head"])
    if model.damper is not None and "damper" in loop_payload:
        model.damper.load_state_dict(loop_payload["damper"])
    if model.neuromodulator is not None and "neuromodulator" in loop_payload:
        model.neuromodulator.load_state_dict(loop_payload["neuromodulator"])
    if model.refiner is not None and "refiner" in loop_payload:
        model.refiner.load_state_dict(loop_payload["refiner"])
    if model.thought_interpreter is not None and "thought_interpreter" in loop_payload:
        model.thought_interpreter.load_state_dict(loop_payload["thought_interpreter"])

    model.eval()
    return model
