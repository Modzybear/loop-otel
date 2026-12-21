# Glass-Box Recurrent-Depth Transformers: OpenTelemetry-Style Observability, Causally Faithful Latent Probes, and Bounded Refinement as an Alignment Primitive

**Release Companion Technical Note · `Qwen3-4B-RDT-Looped-v1`, `Qwen3-4B-RDT-Flash-v1`, & `loop-otel`**  
**Date:** December 2026  
**License:** Apache-2.0

---

## Abstract

Recent interest in looped and latent-reasoning neural architectures has prompted an urgent safety and policy debate: if models think in continuous vector space across recurrent passes without emitting explicit chain-of-thought tokens, can they conceal deceptive intent or destabilize out of human view? At the same time, policy proposals are beginning to treat recursive refinement processes as inherently unmanageable black boxes.

We present an empirical, fully reproducible counter-example at 4B scale (**`Qwen3-4B-RDT-Looped-v1`** and its single-pass compiled sibling **`Qwen3-4B-RDT-Flash-v1`**, built in native BF16 on Apache-2.0 `Qwen/Qwen3-4B-Instruct-2507`) together with **`loop-otel`**, a lightweight, vendor-neutral **OpenTelemetry-compatible observability and governance SDK** for recurrent-depth models. Our experiments demonstrate three concrete results:

1. **Latent depth does not require sacrificing transparency:** A toggleable low-rank `ThoughtInterpreter` (`SimCoT` subspace probe) can remain `off` during normal inference (zero latency tax) and activate on demand (`audit_on_trigger`), while passing live **Causal Interchange Faithfulness** audits (`6 / 6` prompts verified `FAITHFUL`, proving the probe reads causally active reasoning state rather than post-hoc rationalizations).
2. **Belief state and constraint adherence can be made explicitly inspectable mid-loop:** A discrete Vector-Native Session Ontology (`L0`: `HAS_STATE`, `CONSTRAINS`, `DERIVED_FROM`) read strictly read-only inside loops feeds live **contradiction friction** into loop neuromodulation *before* token emission, lifting zero-text masked world-model accuracy from **`20.83% → 83.33%`** (`100.0%` physics conservation, `1.000` `CONFLICT_HALT` F1, `100.0%` cascade invalidation).
3. **Bounded, telemetry-gated iterative refinement improves both capability and auditability:** Compiling multi-loop reasoning into single-pass `RDT-Flash-v1` and re-looping into `RDT-Looped-v1` under strict mathematical guardrails (`betti_1 = 0`, dominant Jacobian eigenvalues $\le 0.9993$, `<= 0.0103%` weight-patch support, live `3σ` auto-rollback circuit breaker) lifts held-out Explicit-CoT accuracy from **`23.34% → 52.50% (1-pass) → 56.34% (3-loop)`** (`3.1×` shorter responses) and Zero-CoT latent reasoning from **`35.24% → 53.92%`**.

We release the model weights, interactive Observatory Space, and `loop-otel` telemetry/governance contract openly so researchers, safety engineers, and policymakers can inspect, challenge, reproduce, and build custom governance or refinement suites on top of an open observability standard.

---

## 1. Why the "Black-Box Loop" Narrative Needs Empirical Testing

In a conventional autoregressive transformer, chain-of-thought (CoT) tokens provide only an *illusion* of complete transparency: explicit CoT can be unfaithful post-hoc rationalization, and the model's internal residual-stream computation across dozens of layers remains uninstrumented. When researchers introduce **Recurrent-Depth Transformers (RDTs)** — iterating a shared core block $r = 0 \dots R-1$ in vector space before decoding — observers rightly ask:

- *Hidden intent:* Could unaligned reasoning occur inside latent iterations invisible to output monitors?
- *Runaway dynamics:* Could recursive iteration amplify harmonic instabilities or out-of-distribution drift?
- *Unbounded self-refinement:* Can iterative model refinement ever be mathematically bounded, audited, and rolled back?

Rather than speculating abstractly, we argue that **instrumented recurrent depth + bounded refinement is an alignment enabler** — precisely because an iterative state transition $h^{(r)} \mapsto h^{(r+1)}$ exposes natural checkpoints where dynamics, belief invariants, and causal probe faithfulness can be measured and governed *between* thoughts, prior to external action or token emission.

---

## 2. Architecture: Glass-Box Recurrent Depth on Native BF16 `Qwen3-4B`

We partition `Qwen/Qwen3-4B-Instruct-2507` (36 pure-attention GQA + QK-Norm layers, strictly native BF16 — no 4-bit quantization and no linear-recurrent SSM/DeltaNet state inside the loop) into three empirically validated stages:

- **Prelude (`layers 0..11`)**: Encodes prompt syntax and surface semantics once, committing persistent KV cache normally.
- **Recurrent Core (`layers 12..23`, looped $r = 0 \dots R-1$)**: Executes iterative latent refinement over a read-only view of persistent KV, bounded by:
  1. **Prelude-Anchored Contractive Residual Refinement (`ContractiveLoopRefiner`)**: Projects each loop update onto the loop-0 RMS sphere (`per_loop_norm_growth = 0.9998`), preventing exponential activation drift.
  2. **Per-Loop Walsh-Hadamard Orthogonal Damping (`WalshHadamardLoopDamper`)**: Norm-preserving signed block-Hadamard mixing that breaks rank-1 Softmax eigenmode resonance.
  3. **Neuromodulatory AdaLN (`NeuromodulatoryController`)**: Zero-initialized FiLM conditioning driven by `[emb(r), budget_rem, entropy, conflict_friction]`.
  4. **Entropy-Guarded PonderNet Halting**: Allows factual queries (`MMLU STEM`) to halt early (`~2.0` loops) while blocking premature halting when next-token entropy remains high (allocating `2.6–6.0` loops on unseen CSP logic).
- **Coda (`layers 24..35`)**: Commits loop-0-anchored recurrent KV (`entropy_gated_decode`), executes atomic L0 ontology commits, and decodes output logits.

---

## 3. Three Pillars of Glass-Box Observability

### 3.1 Toggleable, Causally Faithful `ThoughtInterpreter`
Training an auxiliary decoder to read the *entire* residual stream would crush vector-space reasoning bandwidth back into prose. Instead, `SimCoTSubspaceInterpreter` projects hidden states through a low-rank orthonormal subspace $P_{\text{obs}} \in \mathbb{R}^{64 \times 2560}$ (`2.5%` of hidden dimension) with an annealed auxiliary loss during training. At deployment:
- `mode="off"`: zero compute overhead, pure latent loops.
- `mode="audit_on_trigger"`: zero overhead until a runtime policy detects elevated entropy, oscillation, or invariant conflict.
- **Anti-Steganography Verification (`measure_causal_faithfulness`)**: Perturbing $h^{(r)}$ strictly inside $\text{span}(P_{\text{obs}})$ by scale `0.5` and comparing the interpreter KL shift against downstream model logit KL verifies whether the model actually *uses* the readable subspace. Across 6 diverse prompts, `Qwen3-4B-RDT-Looped-v1` passed **`6 / 6 (100%)`** with mean faithfulness ratio `0.83–1.53` (`16×–30×` above the `0.05` steganography alarm threshold).

### 3.2 Vector-Native Session Ontology (`L0`) & Mid-Loop Contradiction Friction
Rather than relying purely on brittle prompt stuffing for session memory, `L0SessionOntology` maintains discrete typed relational slots (`HAS_STATE`, `CONSTRAINS`, `DERIVED_FROM`) addressed via mean-centered BiSpace keys and normalized Modern Hopfield (HoReN) retrieval:
- **Strict Read-Only-In-Loop Invariant:** Canonical memory is locked read-only across $r = 0 \dots R-1$; recurrent loops read active facts and constraints via zero-initialized Multi-Slot Cross-Attention (`L0ResidualBridge`).
- **Mid-Loop Contradiction Friction:** Between iterations, `NeuralL0ControllerHead` scores candidate hidden states against active constraints and injects `conflict_friction` directly into `NeuromodulatoryController` *and* the `loop-otel` policy hook — enabling `CONFLICT_HALT` before an inconsistent token is emitted.
- **Belief-Revision Cascades:** Updating a premise slot automatically flags dependent `DERIVED_FROM` conclusions stale (`100%` cascade invalidation), eliminating zombie-premise hallucinations.

On our zero-text-injection World-Model benchmark (`n = 48`, where premises and invariants are removed from the text context window after being committed to L0), live L0 lifted masked accuracy from **`20.83%` (vanilla looped) → `83.33%`** (`100.0%` physics conservation, `95.83%` HoReN retrieval, `1.000` `CONFLICT_HALT` F1).

### 3.3 `loop-otel`: Plug-and-Play OpenTelemetry Contract & Governance Hooks
To let external safety teams, deployers, and open-source researchers inspect looped models — or plug in their own refinement suites — we open-source **`loop-otel`** (Apache-2.0):
- **Standardized W3C / OTLP Span Tree:** `rdt.inference` → `rdt.prelude` → `rdt.loop[r]` → `rdt.coda`, carrying dynamical health, entropy, thought-probe, and L0 friction attributes.
- **Zero-Lock-In Exporters:** Works standalone with `InMemoryTraceExporter`, `JSONLTraceExporter`, and `SQLiteTraceExporter`, and bridges directly to any OTLP collector (Grafana Tempo, Jaeger, Honeycomb, Datadog, Arize) via `OTLPBridgeExporter`.
- **Programmable Runtime Governors (`LoopPolicyHook`):** Any user can register a Python callback inspecting each `rdt.loop[r]` span mid-inference and returning `CONTINUE`, `TRIGGER_AUDIT`, `EXTEND_LOOP`, or `CONFLICT_HALT`.

---

## 4. Bounded Iterative Refinement (Flash Compilation → Re-Looping)

To test whether multi-loop gains can be baked back into a 1-pass model without silent instability, we ran a single bounded refinement cycle:
1. **Flash Compilation (`RDT-Flash-v1`)**: Distilled 6-loop teacher trajectories into a single-pass `Qwen3ForCausalLM` trunk under representation-equivalence (`IE <= 0.10`, `GBSM <= 0.10`) and holdout-perplexity gates.
2. **Re-Looping (`RDT-Looped-v1`)**: Re-attached recurrent depth and bounded mid-training stabilization checks (`<= 0.5%` parameter support, `<= 2%` Frobenius norm shift, `<= +0.5%` holdout PPL, plus an automatic `3σ` gradient/loss rollback circuit breaker — which actually fired live during Flash compilation on a real gradient spike and rolled back cleanly!).

| Generation / Model | Eval Mode | Avg Loops | Track B CoT Macro (`n=250`) | Track A Zero-CoT Macro (`n=950`) | Avg CoT Tokens | Dynamical / Faithfulness Audit |
|---|---|---:|---:|---:|---:|---|
| Stock `Qwen3-4B-Instruct-2507` | 1-pass | `1.00` | `23.34%` | `35.24%` | `256.0` | Baseline (opaque 1-pass) |
| **`Qwen3-4B-RDT-Flash-v1`** | **1-pass** | **`1.00`** | **`52.50%`** (`+29.16%`) | **`52.43%`** (`+17.19%`) | **`88.4`** | IE `0.009`, GBSM `0.058`, `3σ` rollback verified |
| **`Qwen3-4B-RDT-Looped-v1`** | `adaptive` | `2.11–2.16` | `54.00%` | `53.07%` | `83.8` | `betti_1 = 0`, `osc = 0.0`, `6/6` Faithful |
| **`Qwen3-4B-RDT-Looped-v1`** | **`3-loop`** | **`3.00`** | **`56.34%`** (`+33.00%`) | `53.75%` | **`81.5`** | `L0 v2 = 83.33%`, `CONFLICT_HALT F1 = 1.000` |
| **`Qwen3-4B-RDT-Looped-v1`** | `6-loop` | `6.00` | — | **`53.92%`** | — | `norm_growth = 0.9998`, `eigs <= 0.9993` |

---

## 5. Policy & Safety Takeaway

Blanket bans on iterative refinement or latent-depth architectures risk throwing away one of the strongest technical pathways to **mechanistically auditable AI**:
- **Transparency is an engineering choice, not an impossibility:** With low-rank causally audited probes (`SimCoT` + interchange verification), explicit typed session ontologies (`L0`), and OpenTelemetry span standards (`loop-otel`), looped models expose *more* verifiable internal state before action than opaque single-pass LLMs.
- **Safety boundaries should target auditability and guardrails, not ban iteration:** Requiring open telemetry schemas, causal-faithfulness tests, dynamical contraction bounds (`betti_1 = 0`), and hard rollback guardrails creates concrete, testable safety standards that both open researchers and regulators can verify independently.

---

## 6. Reproducibility & Honest Caveats

- **Full Reproduction:** Both weights (`Qwen3-4B-RDT-Looped-v1`, `Qwen3-4B-RDT-Flash-v1`), the `loop-otel` SDK, and the Gradio Observatory Space are Apache-2.0 licensed and load in native BF16 on a single 24 GB GPU (e.g., NVIDIA L4).
- **Known Limitations:** Results are demonstrated at 4B scale on English reasoning/code/world-model tasks; pure Zero-CoT mental math still trails Explicit-CoT (`29.6%` vs `74.7%` on GSM8K), and executable MBPP (`70.0%` at `3-loop`) still trails stock `Qwen3-4B` (`74.7%`). Causal faithfulness verifies subspace causal coupling on tested prompts and is a necessary safeguard — not a mathematical proof of alignment under adversarial optimization.
