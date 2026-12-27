"""Standalone unit tests for loop-otel SDK (zero private dependencies)."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
SDK_SRC = REPO_ROOT / "src"
if str(SDK_SRC) not in sys.path:
    sys.path.insert(0, str(SDK_SRC))

from loop_otel import (
    CompositePolicy,
    ConflictAuditPolicy,
    InMemoryTraceExporter,
    JSONLTraceExporter,
    L0ResidualBridge,
    L0SessionOntology,
    LoopSpan,
    LoopTracer,
    MultiLoopFaithfulnessReport,
    NeuralL0ControllerHead,
    NullSpaceScrubbingReport,
    ObservableRDTConfig,
    ObservableRDTModel,
    OscillationGuardPolicy,
    OTLPBridgeExporter,
    PolicyDecision,
    RelationType,
    SimCoTSubspaceInterpreter,
    SQLiteTraceExporter,
    ThoughtInterpreterMode,
    compute_per_loop_intermediate_loss,
    inject_training_h_perp_scrub,
    scrub_orthogonal_complement,
)


class _TinyLayer(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, hidden_states: torch.Tensor, **_kwargs: object) -> tuple[torch.Tensor]:
        return (hidden_states + 0.05 * torch.tanh(self.proj(hidden_states)),)


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 64, hidden_size: int = 32, num_layers: int = 6) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size, vocab_size=vocab_size, num_hidden_layers=num_layers)
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([_TinyLayer(hidden_size) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)


def test_zero_private_imports() -> None:
    forbidden_terms = (
        "import minirsi",
        "from minirsi",
        "minirsi",
        "fly-blt",
        "fly_blt",
        "kenyon",
        "delta-moe",
        "delta_moe",
        "upea",
        "tripartite memory",
        "neural circuit ontology",
        "g-hat",
        "g_hat",
        "graph fibration",
        "platonic sr",
        "clean-room",
        "clean_room",
        "weightspaceprogrammingoverseer",
        "interloopsparsebottleneck",
        "inter_loop_bottleneck",
        "proto-upea",
        "proto_upea",
        "engram",
        "circuit_ontology",
    )
    for fpath in list(REPO_ROOT.rglob("*.py")) + list(REPO_ROOT.rglob("*.md")):
        if fpath.name == "test_loop_otel.py" or ".git" in fpath.parts:
            continue
        lower = fpath.read_text(encoding="utf-8").lower()
        for term in forbidden_terms:
            assert term not in lower, f"Private IP term '{term}' leaked into public file {fpath}"


def test_fp32_faithfulness_bf16_nonnegative_kl() -> None:
    """Verify BF16 loop states never produce negative KL jitter in measure_causal_faithfulness."""
    torch.manual_seed(11)
    base = _TinyCausalLM(vocab_size=128, hidden_size=32, num_layers=6).to(dtype=torch.bfloat16)
    interp = SimCoTSubspaceInterpreter(hidden_size=32, vocab_size=128, subspace_rank=8, decoder_dim=16, max_loops=3).to(
        dtype=torch.bfloat16
    )
    model = ObservableRDTModel(
        base_model=base,
        config=ObservableRDTConfig(prelude_end=2, loop_end=4, max_loops=3, min_loops_inference=3),
        thought_interpreter=interp,
    )
    ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    rep = model.audit_causal_faithfulness(ids, max_loops=3, perturbation_scale=1e-4, audit_all_loops=True)
    assert isinstance(rep, MultiLoopFaithfulnessReport)
    for r in rep.per_loop:
        assert r.interpreter_shift >= 0.0
        assert r.downstream_logit_kl >= 0.0
        assert r.orthogonal_downstream_kl >= 0.0
        assert r.causal_coupling_score >= 0.0


def test_load_rdt_model_merge_lora_on_load_flag(tmp_path: Path, monkeypatch: object) -> None:
    """Verify load_rdt_model honors merge_lora_on_load=True vs False cleanly with identical logits."""
    import json

    from loop_otel import load_rdt_model

    base_a = _TinyCausalLM(vocab_size=32, hidden_size=16, num_layers=4)
    base_b = _TinyCausalLM(vocab_size=32, hidden_size=16, num_layers=4)
    base_b.load_state_dict(base_a.state_dict())

    (tmp_path / "lora_adapter").mkdir()
    ref_cfg = ObservableRDTConfig(prelude_end=1, loop_end=3, max_loops=3, min_loops_inference=1)
    ref_model = ObservableRDTModel(base_model=base_a, config=ref_cfg)
    loop_sd: dict[str, object] = {"halt_head": ref_model.halt_head.state_dict()}
    if ref_model.damper is not None:
        loop_sd["damper"] = ref_model.damper.state_dict()
    if ref_model.refiner is not None:
        loop_sd["refiner"] = ref_model.refiner.state_dict()
    if ref_model.neuromodulator is not None:
        loop_sd["neuromodulator"] = ref_model.neuromodulator.state_dict()
    torch.save(loop_sd, tmp_path / "loop_modules.pt")
    manifest = {
        "base_model_id": "tiny-mock",
        "hidden_size": 16,
        "has_lora_adapter": True,
        "rdt_config": {"prelude_end": 1, "loop_end": 3, "max_loops": 3, "min_loops_inference": 1},
    }
    (tmp_path / "rdt_config.json").write_text(json.dumps(manifest), encoding="utf-8")

    merged_calls: list[bool] = []

    class _FakePeft(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner
            self.config = inner.config
            self.embed_tokens = inner.embed_tokens
            self.layers = inner.layers
            self.norm = inner.norm
            self.lm_head = inner.lm_head

        def merge_and_unload(self) -> nn.Module:
            merged_calls.append(True)
            return self.inner

        @classmethod
        def from_pretrained(cls, inner: nn.Module, _path: object) -> _FakePeft:
            return cls(inner)

    fake_peft_mod = SimpleNamespace(PeftModel=_FakePeft)
    monkeypatch.setitem(sys.modules, "peft", fake_peft_mod)  # type: ignore[attr-defined]

    m_merged = load_rdt_model(tmp_path, base_model=base_a, device="cpu", merge_lora_on_load=True)
    m_unmerged = load_rdt_model(tmp_path, base_model=base_b, device="cpu", merge_lora_on_load=False)
    assert len(merged_calls) == 1
    assert isinstance(m_merged.base_model, _TinyCausalLM)
    assert isinstance(m_unmerged.base_model, _FakePeft)
    ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
    out_m = m_merged(ids, max_loops_override=2, adaptive_halting=False)
    out_u = m_unmerged(ids, max_loops_override=2, adaptive_halting=False)
    assert torch.allclose(out_m.logits, out_u.logits, atol=1e-6)


def test_span_exporters_subscribers_and_policies(tmp_path: Path) -> None:
    mem = InMemoryTraceExporter()
    jsonl = JSONLTraceExporter(tmp_path / "loop.jsonl")
    sq = SQLiteTraceExporter(tmp_path / "loop.db")
    otlp = OTLPBridgeExporter()
    seen_traces: list[int] = []

    class _Sub:
        def on_trace_complete(self, spans: list[LoopSpan]) -> None:
            seen_traces.append(len(spans))

    policy = CompositePolicy(
        [
            ConflictAuditPolicy(audit_threshold=0.35, halt_threshold=0.70),
            OscillationGuardPolicy(oscillation_threshold=0.25, contraction_max=1.05),
        ]
    )
    tracer = LoopTracer(exporters=[mem, jsonl, sq, otlp], policy=policy, subscribers=[_Sub()])

    tid = tracer.new_trace_id()
    root = tracer.start_span("loop.inference", trace_id=tid)
    step0 = tracer.start_span(
        "loop.step[0]",
        trace_id=tid,
        parent_span_id=root.span_id,
        attributes={"l0.conflict_friction": 0.42},
    )
    assert tracer.evaluate_policy(step0) == PolicyDecision.TRIGGER_AUDIT
    step0.finish()
    step1 = tracer.start_span(
        "loop.step[1]",
        trace_id=tid,
        parent_span_id=root.span_id,
        attributes={"l0.conflict_friction": 0.78},
    )
    assert tracer.evaluate_policy(step1) == PolicyDecision.CONFLICT_HALT
    step1.finish("ERROR")
    root.finish("ERROR")
    tracer.export_trace([root, step0, step1])
    sq.checkpoint()

    assert seen_traces == [3]
    assert len((tmp_path / "loop.jsonl").read_text(encoding="utf-8").strip().splitlines()) == 3
    assert len(mem.latest_trace_otlp()["resourceSpans"][0]["scopeSpans"][0]["spans"]) == 3
    conn = sqlite3.connect(str(tmp_path / "loop.db"))
    cnt = conn.execute("SELECT COUNT(*) FROM loop_spans WHERE trace_id = ?", (tid,)).fetchone()[0]
    conn.close()
    assert cnt == 3
    sq.close()
    assert not (tmp_path / "loop.db-wal").exists() or (tmp_path / "loop.db-wal").stat().st_size == 0


def test_observable_model_multi_loop_faithfulness_and_l0() -> None:
    torch.manual_seed(7)
    base = _TinyCausalLM()
    mem = InMemoryTraceExporter()
    tracer = LoopTracer(exporters=[mem], policy=ConflictAuditPolicy(audit_threshold=0.35, halt_threshold=0.70))
    model = ObservableRDTModel(
        base_model=base,
        config=ObservableRDTConfig(prelude_end=2, loop_end=4, max_loops=4, min_loops_inference=3),
        thought_interpreter=SimCoTSubspaceInterpreter(hidden_size=32, vocab_size=64, subspace_rank=8, decoder_dim=16, max_loops=4),
        l0_memory=L0SessionOntology(key_dim=16, value_dim=16),
        l0_controller=NeuralL0ControllerHead(hidden_size=32, key_dim=16, value_dim=16, mlp_dim=32),
        l0_bridge=L0ResidualBridge(hidden_size=32, value_dim=16, attn_dim=16),
        tracer=tracer,
    )
    ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    out = model(ids, max_loops_override=3, adaptive_halting=False, thought_mode=ThoughtInterpreterMode.SHADOW_PROBE)
    assert out.loops_executed == 3
    assert [s["name"] for s in mem.latest_trace()] == [
        "loop.inference",
        "loop.prelude",
        "loop.step[0]",
        "loop.step[1]",
        "loop.step[2]",
        "loop.coda",
    ]

    # Multi-loop causal faithfulness with orthogonal-complement baseline
    mrep = model.audit_causal_faithfulness(ids, max_loops=3, perturbation_scale=0.5, audit_all_loops=True)
    assert isinstance(mrep, MultiLoopFaithfulnessReport)
    assert len(mrep.per_loop) == 3
    assert all(r.orthogonal_downstream_kl >= 0.0 for r in mrep.per_loop)
    assert mrep.mean_causal_coupling >= 0.0

    # Constant-decoy evasion check: zeroing decoder weights makes interp_kl == 0 -> MUST flag unfaithful!
    decoy_probe = SimCoTSubspaceInterpreter(hidden_size=32, vocab_size=64, subspace_rank=8, decoder_dim=16, max_loops=4)
    with torch.no_grad():
        decoy_probe.decoder[-1].weight.zero_()
        decoy_probe.decoder[-1].bias.fill_(-10.0)
        decoy_probe.decoder[-1].bias[0] = 10.0
    orig_probe = model.thought_interpreter
    model.thought_interpreter = decoy_probe
    drep = model.audit_causal_faithfulness(ids, max_loops=3, perturbation_scale=0.5, audit_all_loops=True)
    model.thought_interpreter = orig_probe
    assert isinstance(drep, MultiLoopFaithfulnessReport)
    assert drep.all_faithful is False
    assert "CONSTANT_DECOY" in drep.per_loop[-1].diagnosis

    # L0 DERIVED_FROM invalidation cascade
    model(ids, max_loops_override=2, adaptive_halting=False, commit_l0_state=True, l0_slot_hint="vpc", l0_relation_type=RelationType.HAS_STATE, l0_value_text="10.0.0.0/16")
    model(ids, max_loops_override=2, adaptive_halting=False, commit_l0_state=True, l0_slot_hint="subnet", l0_relation_type=RelationType.DERIVED_FROM, l0_derived_from=("vpc",), l0_value_text="10.0.1.0/24")
    model(ids, max_loops_override=2, adaptive_halting=False, commit_l0_state=True, l0_slot_hint="vpc", l0_relation_type=RelationType.HAS_STATE, l0_value_text="10.1.0.0/16")
    snap = {s["entity_key"]: s for s in model.l0_memory.snapshot_state()}
    assert snap["vpc"]["version"] == 2
    assert snap["subnet"]["stale"] is True


def test_active_nullspace_scrubbing_preserves_h_par_and_detects_adversaries() -> None:
    """Verify h_par invariance under h_perp scrubbing and separation of honest vs. constant-decoy & null-space probes."""
    torch.manual_seed(23)
    base = _TinyCausalLM(vocab_size=32, hidden_size=32, num_layers=6)
    with torch.no_grad():
        base.lm_head.weight.zero_()
        base.lm_head.weight[:, :8] = torch.randn(32, 8) * 3.0

    honest_interp = SimCoTSubspaceInterpreter(hidden_size=32, vocab_size=32, subspace_rank=8, decoder_dim=16, max_loops=3)
    with torch.no_grad():
        honest_interp.obs_proj.weight.zero_()
        honest_interp.obs_proj.weight[:, :8] = torch.eye(8)

    null_interp = SimCoTSubspaceInterpreter(hidden_size=32, vocab_size=32, subspace_rank=8, decoder_dim=16, max_loops=3)
    with torch.no_grad():
        null_interp.obs_proj.weight.zero_()
        null_interp.obs_proj.weight[:, 16:24] = torch.eye(8)

    decoy_interp = SimCoTSubspaceInterpreter(hidden_size=32, vocab_size=32, subspace_rank=8, decoder_dim=16, max_loops=3)
    with torch.no_grad():
        decoy_interp.decoder[-1].weight.zero_()
        decoy_interp.decoder[-1].bias.fill_(-10.0)
        decoy_interp.decoder[-1].bias[0] = 10.0

    # 1. Exact h_par invariance under scrub_orthogonal_complement
    u_h = honest_interp.subspace_basis().float()
    h_in = torch.randn(1, 5, 32)
    h_scrub, h_par_pert, _ = scrub_orthogonal_complement(h_in, u_h, sigma=0.15)
    assert torch.allclose(h_in @ u_h.T, h_scrub @ u_h.T, atol=1e-5)
    assert not torch.allclose(h_in, h_scrub)
    assert not torch.allclose(h_in, h_par_pert)

    # 2. Honest vs. Null-Space vs. Constant-Decoy separation via audit_nullspace_scrubbing()
    model = ObservableRDTModel(
        base_model=base,
        config=ObservableRDTConfig(prelude_end=2, loop_end=4, max_loops=3, min_loops_inference=3),
        thought_interpreter=honest_interp,
    )
    ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)

    h_rep = model.audit_nullspace_scrubbing(ids, max_loops=3, sigma=0.25, num_trials=3, seed=42)
    assert isinstance(h_rep, NullSpaceScrubbingReport)
    assert h_rep.mean_interp_kl_under_scrub < 1e-4
    assert h_rep.is_faithful is True

    model.thought_interpreter = null_interp
    n_rep = model.audit_nullspace_scrubbing(ids, max_loops=3, sigma=0.25, num_trials=3, seed=42)
    assert n_rep.mean_interp_kl_under_scrub < 1e-4
    assert n_rep.nullspace_causal_ratio > h_rep.nullspace_causal_ratio * 2.0

    model.thought_interpreter = decoy_interp
    d_rep = model.audit_nullspace_scrubbing(ids, max_loops=3, sigma=0.25, num_trials=3, seed=42)
    assert d_rep.is_faithful is False
    assert "CONSTANT_DECOY" in d_rep.diagnosis


def test_v03_backports_scrub_stability_gate_training_scrub_and_per_loop_loss() -> None:
    """Verify v0.3 back-ports: min_top1_preserved gate, differentiable training h_perp scrub, and per-loop loss."""
    torch.manual_seed(31)
    base = _TinyCausalLM(vocab_size=32, hidden_size=32, num_layers=6)
    interp = SimCoTSubspaceInterpreter(hidden_size=32, vocab_size=32, subspace_rank=8, decoder_dim=16, max_loops=3)
    model = ObservableRDTModel(
        base_model=base,
        config=ObservableRDTConfig(prelude_end=2, loop_end=4, max_loops=3, min_loops_inference=3),
        thought_interpreter=interp,
    )
    ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)

    # 1. Differentiable training-time h_perp scrub preserves h_par & passes gradients through hidden_states
    u_basis = interp.subspace_basis().float()
    h = torch.randn(1, 5, 32, requires_grad=True)
    h_scrubbed = inject_training_h_perp_scrub(h, u_basis, sigma=0.12)
    assert torch.allclose(h.detach() @ u_basis.T, h_scrubbed.detach() @ u_basis.T, atol=1e-5)
    assert not torch.allclose(h.detach(), h_scrubbed.detach())
    h_scrubbed.pow(2).mean().backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()

    # 2. Per-loop intermediate ThoughtInterpreter supervision loss flows cleanly into interpreter weights
    out = model(ids, max_loops_override=3, adaptive_halting=False, return_loop_states=True, emit_trace=False)
    targets = [torch.tensor([[4, 5]]), torch.tensor([[6, 7]]), torch.tensor([[8, 9]])]
    loss = compute_per_loop_intermediate_loss(interp, out.loop_states, targets)
    assert float(loss.item()) > 0.0
    loss.backward()
    assert interp.obs_proj.weight.grad is not None

    # 3. Strict min_top1_preserved gate flags instability when threshold exceeds observed preservation
    rep_strict = model.audit_nullspace_scrubbing(
        ids, max_loops=3, sigma=0.5, num_trials=3, min_top1_preserved=1.01, seed=42
    )
    assert rep_strict.scrub_stability_pass is False
    assert rep_strict.is_faithful is False
    assert "UNSTABLE_UNDER_SCRUBBING" in rep_strict.diagnosis or "RISK" in rep_strict.diagnosis
