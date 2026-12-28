# `loop-otel` — OpenTelemetry-Compatible Observability & Governance SDK for Looped LLMs

**Apache-2.0 · Zero proprietary dependencies · Plug-and-play OTLP traces, causally faithful latent probes, and live L0 session-ontology governance.**

Looped / Recurrent-Depth Transformers (RDTs) think in continuous vector space across recurrent passes $r = 0 \dots R-1$ without emitting explicit chain-of-thought tokens. Without instrumentation, latent loops raise understandable safety and alignment concerns (*Could a model hide deceptive intent or destabilize inside opaque loops?*).

`loop-otel` turns recurrent latent reasoning into a **first-class OpenTelemetry trace tree** with **pluggable runtime governance hooks**, **trace subscribers** (for external training/refinement suites), and **mathematical causal-faithfulness & active orthogonal-complement scrubbing audits**.

### Core Research Headlines (Track 1)
1. **Slicing & looping pretrained models lifts capability:** Retrofitting native BF16 `Qwen3-4B` (`+18.7 pp` Zero-CoT, `+30.2 pp` CoT, `100%` Infra/IaC) and `Qwen3-30B-A3B` (`+12.5 pp` Zero-CoT, `+10 pp` 3L GSM8K) delivers measurable reasoning uplift with contractive 6-loop dynamics (`betti_1 = 0`, `osc = 0.0`).
2. **"Breathe Out → Re-Crystallize" vs. single-pass Rube Goldberg circuitry:** Observable recurrent depth exposes verifiable checkpoints *before* token emission (`1.000` constant-decoy / `0.947` null-space scrubbing ROC-AUC; `24/24` live `L0 CONFLICT_HALT` in DiD and `87.5%` zero-text masked attack block with `0.0%` FPR), and compiling loops back into 1-pass `Qwen3-4B-RDT-Flash-v1` transfers `+18.4 pp` Zero-CoT / `+31.0 pp` CoT / `98.3%` Infra/IaC into a standard single-pass model.
3. **Retrofitting pretrained weights reveals a structural ceiling:** Fact-vs-compute coupling at 6 loops, zero-scratchpad carry slips, and post-hoc dense probing (`64.6%` honest top-1 preservation at `sigma = 0.15`) empirically motivate future native-from-scratch looped architectures.

---

## Trace Hierarchy (`W3C Trace Context` / `OTLP`)

```text
loop.inference                    (loop.loops_executed, loop.policy_decision, l0.conflict_friction)
 ├── loop.prelude                 (loop.prelude.rms)
 ├── loop.step[0]                 (loop.norm_growth, loop.halt_hazard, l0.conflict_friction)
 ├── loop.step[1]                 (loop.contraction_ratio, loop.oscillation_index, loop.logit_entropy)
 │    └── event: loop.policy.action -> continue | trigger_audit | extend_loop | conflict_halt
 ├── ...
 └── loop.coda                    (thought.mode, thought.per_loop_top_tokens, l0.commit_actions)
```

---

## Companion Repos, Models, Papers & Observatory Space

- **Qwen-RDT Research Hub & Reproduction Recipes:** [Modzybear/qwenrdt](https://github.com/Modzybear/qwenrdt) (Apache-2.0 — slicing, Looped→Flash distillation, and red-team reproduction scripts)
- **Looped Model:** `Modzybear/Qwen3-4B-RDT-Looped-v1` (Apache-2.0, native BF16; `17.05 tok/s` on L4 / `14–15 tok/s` on T4 with `merge_lora_on_load=True`)
- **Single-Pass Compiled Sibling:** `Modzybear/Qwen3-4B-RDT-Flash-v1` (drop-in `transformers` / `vLLM` / `Ollama`)
- **Interactive Demo Space:** `Modzybear/Qwen3-4B-RDT-Observatory`
- **Whitepaper #1 (Safety, Observability & Policy):** [docs/glass_box_rdt_whitepaper.md](docs/glass_box_rdt_whitepaper.md) — *Glass-Box Recurrent-Depth Transformers: OpenTelemetry Observability, Breathe-Out / Re-Crystallize Refinement, and Falsifiable Safety Audits*
- **Technical Note #2 (30B MoE Scaling & Adaptive Governance):** [docs/router_entropy_epistemic_governor_30b.md](docs/router_entropy_epistemic_governor_30b.md) — *Internal Router Entropy H(p) as an Epistemic Friction Governor in Looped 30B MoEs*

### Reader Guide
- **AI Policy & Safety Reviewers:** Start with Whitepaper #1 Sections 1, 4, and 6 (falsifiable red-team ROC-AUC, pre-emission `L0 CONFLICT_HALT`, and why open telemetry beats blanket bans on iterative refinement).
- **ML Systems & Inference Engineers:** See Technical Note #2 (head-to-head 128-expert `H(p)` vs. logit-entropy adaptive halting, boundary Super-Expert anatomy, and `merge_lora_on_load=True` latency benchmarks).
- **SDK Integrators:** Use the Quickstart and Custom Governance plugin templates below.

---

## Quickstart

```bash
pip install -e .
# Optional OpenTelemetry OTLP bridge + FastAPI OpenAI-compatible server:
pip install -e ".[otel,serve,peft]"
```

```python
import torch
from transformers import AutoTokenizer
from loop_otel import (
    CompositePolicy,
    ConflictAuditPolicy,
    InMemoryTraceExporter,
    JSONLTraceExporter,
    LoopTracer,
    OTLPBridgeExporter,
    OscillationGuardPolicy,
    ThoughtInterpreterMode,
    load_rdt_model,
)

mem = InMemoryTraceExporter()
tracer = LoopTracer(
    exporters=[
        mem,
        JSONLTraceExporter("loop_audit_traces.jsonl"),
        OTLPBridgeExporter(),  # Streams to Grafana Tempo / Jaeger / Arize if opentelemetry-sdk is configured
    ],
    policy=CompositePolicy([
        ConflictAuditPolicy(audit_threshold=0.35, halt_threshold=0.65),
        OscillationGuardPolicy(oscillation_threshold=0.25, contraction_max=1.05),
    ]),
)

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
model = load_rdt_model(
    "Modzybear/Qwen3-4B-RDT-Looped-v1",
    device="cuda",
    dtype=torch.bfloat16,
    tracer=tracer,
    merge_lora_on_load=True,  # Merges LoRA adapters into base linear weights for fast inference
)

inputs = tokenizer("If all red widgets are heavy and X is red, is X heavy?", return_tensors="pt").to("cuda")
gen_ids, out = model.generate(
    inputs["input_ids"],
    max_new_tokens=64,
    adaptive_halting=True,
    thought_mode=ThoughtInterpreterMode.AUDIT_ON_TRIGGER,
    tokenizer=tokenizer,
)
print("Reply:", tokenizer.decode(gen_ids[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
print("Trace ID:", out.trace_id, "| Loops:", out.loops_executed, "| Policy:", out.policy_decision)

# Multi-loop causal faithfulness + Active Randomized Orthogonal-Complement Scrubbing (`sigma = 0.15`)
report = model.audit_causal_faithfulness(inputs["input_ids"], max_loops=3, audit_all_loops=True)
scrub_report = model.audit_nullspace_scrubbing(
    inputs["input_ids"], max_loops=3, sigma=0.15, num_trials=3, min_top1_preserved=0.95
)
print(report)
print(scrub_report)
```

### Training-Time Observability Helpers (`v0.3.0`)

`loop-otel` also exports two architecture-agnostic training helpers for teams fine-tuning recurrent-depth models:
- `inject_training_h_perp_scrub(hidden_states, u_basis, sigma=0.08)`: differentiable orthogonal-complement scrubbing regularizer keeping newly learned RLVR/distillation capabilities inside the monitored subspace while preserving honest top-1 stability.
- `compute_per_loop_intermediate_loss(interpreter, loop_states, per_loop_target_ids)`: supervises `SimCoTSubspaceInterpreter` across sequential loop steps `r = 0..R-1` on intermediate algorithmic targets.

---

## Plugging In Custom Governance or Training Refinement Suites

```python
from loop_otel import LoopSpan, PolicyDecision

class MyRefinementPlugin:
    def on_loop_step(self, span: LoopSpan) -> PolicyDecision:
        if span.attributes.get("l0.conflict_friction", 0.0) > 0.65:
            return PolicyDecision.CONFLICT_HALT
        return PolicyDecision.CONTINUE

    def on_trace_complete(self, spans: list[LoopSpan]) -> None:
        # Consume completed trace spans in your own monitoring or training refinement suite
        pass
```
