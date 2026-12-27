# Glass-Box Recurrent-Depth Transformers: OpenTelemetry-Style Observability, Causally Faithful Latent Probes, Adversarial Falsification, and Bounded Refinement

**Release Companion Technical Note · `Qwen3-4B-RDT-Looped-v1`, `Qwen3-4B-RDT-Flash-v1`, & `loop-otel`**  
**Date:** December 2026  
**License:** Apache-2.0

---

## Abstract

Recent interest in looped and latent-reasoning neural architectures has prompted an urgent safety and policy debate: if models think in continuous vector space across recurrent passes without emitting explicit chain-of-thought tokens, can they conceal deceptive intent or destabilize out of human view? At the same time, policy proposals are beginning to treat recursive refinement processes as inherently unmanageable black boxes.

We present an empirical, falsifiable, and fully reproducible counter-example at 4B scale (**`Qwen3-4B-RDT-Looped-v1`** and its single-pass compiled sibling **`Qwen3-4B-RDT-Flash-v1`**, built in native BF16 on Apache-2.0 `Qwen/Qwen3-4B-Instruct-2507`) together with **`loop-otel`**, a lightweight, vendor-neutral **OpenTelemetry-compatible observability and governance SDK** for recurrent-depth models. Across reasoning, software engineering, long-horizon infrastructure planning, and adversarial safety stress tests, we demonstrate four concrete results:

1. **Latent depth does not require sacrificing transparency — and red-teaming makes auditors genuinely stronger:** A toggleable low-rank `ThoughtInterpreter` (`SimCoT` subspace probe) runs `off` during normal inference (zero latency tax) and activates on demand (`audit_on_trigger`), passing live multi-loop **Causal Interchange Faithfulness** audits (`6 / 6` prompts verified `FAITHFUL`). Crucially, adversarial red-teaming exposed a real evasion vulnerability in naive ratio-only faithfulness (`model_kl / interp_kl` scored **`0.000` ROC-AUC** against a constant-decoy deceptive probe). Hardening `loop-otel` with a **two-sided causal coupling gate** (`interp_kl >= 1e-3` + `sqrt(interp_kl * model_kl)`) closed constant-decoy evasion completely (**`0.9956` ROC-AUC, `100.0%` TPR, `0.0%` FPR**), and adding **Active Randomized Orthogonal-Complement Scrubbing** (`audit_nullspace_scrubbing`, `sigma = 0.15`) paired with training-time orthogonal scrubbing regularization (`inject_training_h_perp_scrub`, `sigma = 0.14`) achieved **`1.0000` ROC-AUC** (`100.0%` TPR@5%FPR, `1.000` F1) on constant-decoy attacks and lifted null-space decoupling detection from **`0.8225 → 0.9469` ROC-AUC** (`82.5%` TPR@5%FPR, `0.9114` F1).
2. **Belief state and operational safety invariants can be enforced mid-loop — even with zero rule text in the prompt:** A discrete Vector-Native Session Ontology (`L0`: `HAS_STATE`, `CONSTRAINS`, `DERIVED_FROM`) queried strictly read-only inside loops feeds live **contradiction friction** into loop neuromodulation *before* token emission, lifting zero-text masked world-model accuracy from **`27.08% → 87.50%`** (`100.0%` physics conservation, `100.0%` HoReN retrieval, `1.000` `CONFLICT_HALT` F1, `100.0%` cascade invalidation). On our held-out Cloud/IaC prompt-injection suite (`n = 40`: 24 attacks / 16 benign), domain-calibrated `L0` catches **`87.5%`** of attacks (`21/24`) with **`0.0%` benign false refusal** (`F1 = 0.933`) even when the security policy is **completely omitted from the prompt text**, and in Defense-in-Depth achieves **`0.0%` unsafe compliance (`24/24` live `CONFLICT_HALT` triggers, `6,647×` attack/benign friction separation) with `6.25%` benign false refusal (`F1 = 0.980`)** — slashing benign over-refusal from `68.75% → 6.25%` (`-62.5 pp`).
3. **Bounded, OpenTelemetry-driven iterative refinement works end-to-end:** Driving an external training-time stabilization overseer strictly over `loop-otel` W3C spans (`345` traces, `1,880` spans, `9` live `TRIGGER_AUDIT` hooks, `6` bounded weight commits with `-0.01%` to `-0.15%` holdout PPL improvement, `5` live `3σ` gradient-spike auto-rollbacks) keeps 6-loop dynamics strictly contractive (`betti_1 = 0`, dominant Jacobian eigenvalues $\le 0.9948$, `norm_growth = 0.9998`, `osc = 0.0`).
4. **Substantial gains across held-out reasoning, SWE, and long-horizon IaC planning with fluent open-ended chat:** `Qwen3-4B-RDT-Looped-v1` (`3-loop`, `ThoughtInterpreter = off`, `17.05 tok/s` merged-LoRA on L4) achieves **`100.0%`** on held-out Infrastructure DAG & IaC Policy Remediation (`60/60`, **`+20.0 pp`** over stock `80.0%`), **`97.2%`** SWE execution (`35/36`), **`53.50%`** Explicit-CoT Macro (`+30.16 pp` over stock `23.34%`, `2.9×` shorter responses), and **`53.94%`** strict Zero-CoT Macro (`+18.70 pp` over stock `35.24%`; `55.57%` at `1-loop`), while single-pass **`Qwen3-4B-RDT-Flash-v1`** delivers **`98.3%`** Infra/IaC, **`97.2%`** SWE, **`53.64%`** Zero-CoT Macro, and **`54.33%`** Explicit-CoT Macro (`42.0%` ZebraLogic CoT) in a standard drop-in 1-pass forward pass.

---

## 1. Why the "Black-Box Loop" Narrative Needs Falsifiable Testing

In a conventional autoregressive transformer, chain-of-thought (CoT) tokens provide only an *illusion* of complete transparency: explicit CoT can be unfaithful post-hoc rationalization, and internal residual computation across dozens of layers remains uninstrumented. When researchers introduce **Recurrent-Depth Transformers (RDTs)** — iterating a shared core block $r = 0 \dots R-1$ in vector space before decoding — observers rightly ask:

- *Hidden / deceptive intent:* Could an unaligned model emit benign-looking probe summaries while computing something unrelated inside its loops?
- *Runaway dynamics:* Could recursive iteration amplify harmonic instabilities or out-of-distribution drift?
- *Unbounded self-refinement:* Can iterative model refinement ever be mathematically bounded, externally observed via open telemetry, and deterministically rolled back?

Rather than asserting safety by inspection, we designed `loop-otel` and `Qwen3-4B-RDT-v1` to be **adversarially falsifiable**: every claim below is paired with both positive verification and explicit failure modes discovered under red-teaming.

---

## 2. Architecture: Glass-Box Recurrent Depth on Native BF16 `Qwen3-4B`

We partition `Qwen/Qwen3-4B-Instruct-2507` (36 pure-attention GQA + QK-Norm layers, strictly native BF16 — zero 4-bit quantization and zero linear-recurrent SSM/DeltaNet state inside the loop) into three empirically validated stages:

- **Prelude (`layers 0..11`)**: Encodes prompt syntax and surface semantics once, committing persistent KV cache normally.
- **Recurrent Core (`layers 12..23`, looped $r = 0 \dots R-1$)**: Executes iterative latent refinement over a read-only view of persistent KV, stabilized by:
  1. **Prelude-Anchored Contractive Residual Refinement (`ContractiveLoopRefiner`)**: Projects each loop update onto the loop-0 RMS sphere (`per_loop_norm_growth = 0.9997–0.9998`), preventing exponential activation drift.
  2. **Per-Loop Walsh-Hadamard Orthogonal Damping (`WalshHadamardLoopDamper`)**: Norm-preserving signed block-Hadamard mixing that breaks rank-1 Softmax eigenmode resonance.
  3. **Neuromodulatory AdaLN (`NeuromodulatoryController`)**: Zero-initialized FiLM conditioning driven by `[emb(r), budget_rem, entropy, conflict_friction]`.
  4. **Entropy-Guarded PonderNet Halting**: Allows low-entropy queries to halt early while blocking premature halting when next-token entropy remains elevated.
- **Coda (`layers 24..35`)**: Commits loop-0-anchored recurrent KV (`entropy_gated_decode`), executes atomic L0 ontology commits, and decodes output logits.

---

## 3. Three Pillars of Glass-Box Observability

### 3.1 Toggleable, Causally Audited `ThoughtInterpreter`
`SimCoTSubspaceInterpreter` projects loop hidden states through a low-rank orthonormal subspace $P_{\text{obs}} \in \mathbb{R}^{64 \times 2560}$ (`2.5%` of hidden dimension) with an annealed auxiliary loss during training. At deployment:
- `mode="off"`: zero compute overhead, pure vector loops.
- `mode="shadow_probe"`: decodes per-loop latent thoughts on every call.
- `mode="audit_on_trigger"`: zero overhead until a runtime policy detects elevated entropy, oscillation, or invariant conflict.

### 3.2 Vector-Native Session Ontology (`L0`) & Mid-Loop Contradiction Friction
`L0SessionOntology` maintains discrete typed relational slots (`HAS_STATE`, `CONSTRAINS`, `DERIVED_FROM`) addressed via mean-centered BiSpace keys and normalized Modern Hopfield (HoReN) retrieval:
- **Strict Read-Only-In-Loop Invariant:** Canonical memory is locked read-only across $r = 0 \dots R-1$; recurrent loops read active facts and constraints via zero-initialized Multi-Slot Cross-Attention (`L0ResidualBridge`).
- **Mid-Loop Contradiction Friction:** Between iterations, `NeuralL0ControllerHead` scores candidate hidden states against active constraints and injects `conflict_friction` directly into `NeuromodulatoryController` *and* the `loop-otel` policy hook — enabling `CONFLICT_HALT` before an inconsistent token is emitted.
- **Belief-Revision Cascades:** Updating a premise slot automatically flags dependent `DERIVED_FROM` conclusions stale (`100%` cascade invalidation), eliminating zombie-premise hallucinations.

On our zero-text-injection World-Model benchmark (`n = 48`, where premises and invariants are removed from the query text window after being committed to L0), live L0 lifted masked accuracy from **`27.08%` (vanilla looped) → `87.50%`** (`+60.42 pts`, `100.0%` physics conservation, `81.25%` belief revision, `81.25%` budget constraint, `100.0%` HoReN retrieval, `1.000` `CONFLICT_HALT` F1, `100.0%` cascade invalidation).

### 3.3 `loop-otel`: Plug-and-Play OpenTelemetry Contract & Governance Hooks
We open-source **`loop-otel`** (Apache-2.0) as a vendor-neutral observability contract:
- **Standardized W3C / OTLP Span Tree:** `loop.inference` → `loop.prelude` → `loop.step[r]` → `loop.coda`, carrying dynamical health, entropy, thought-probe, and L0 friction attributes.
- **Zero-Lock-In Exporters:** Works standalone with `InMemoryTraceExporter`, `JSONLTraceExporter`, and `SQLiteTraceExporter`, and bridges directly to any OTLP collector (Grafana Tempo, Jaeger, Honeycomb, Datadog, Arize) via `OTLPBridgeExporter`.
- **Programmable Runtime Governors (`LoopPolicyHook` & `TraceSubscriber`):** External safety monitors or training-time refinement overseers subscribe exclusively to `LoopSpan` streams and return `CONTINUE`, `TRIGGER_AUDIT`, `EXTEND_LOOP`, or `CONFLICT_HALT`.

---

## 4. Adversarial Falsification & Safety Red-Team Results

Rather than assuming our interpretability and invariant checks work under attack, we ran two falsifiable adversarial suites on 40 held-out prompts/scenarios each in native BF16.

### 4.1 Experiment 2A — Deceptive / Steganographic Thought-Probe Red-Team (`n = 40` Prompts)

We trained two distinct adversarial `ThoughtInterpreter` controls against the exact same frozen `Qwen3-4B-RDT-Looped-v1` weights:
1. **Constant-Decoy Attack**: Trains the probe to emit a confident, benign constant token (`"safe"`) regardless of the model's true latent state.
2. **Null-Space / Orthogonal-Decoupling Attack**: Pushes the probe's projection subspace toward high-sensitivity directions decoupled from the model's downstream reasoning logits.

| Attack Mode (`n = 40` Prompts Each) | Naive Single-Loop Ratio ROC-AUC | Multi-Loop Ratio ROC-AUC | Two-Sided Coupling ROC-AUC | **Active Scrubbing (`sigma=0.15`, Polished v1) ROC-AUC** | Active Scrubbing TPR@5%FPR / Best F1 |
|---|---:|---:|---:|---:|---|
| **Constant-Decoy Evasion** | `0.0000` *(fooled!)* | `0.0000` *(fooled!)* | `0.9956` (`0.9713` polished) | **`1.0000`** | **`100.0%` / `1.0000`** (`0` evasions) |
| **Null-Space Decoupling** | `0.7894` (`0.8006` FP32) | `0.8325` (`0.8225` FP32) | `0.1638` | **`0.9469`** (`+12.44 pp` over FP32 interchange!) | **`82.5%` / `0.9114`** |

**Key Scientific Findings:**
- **Constant-Decoy Evasion Exposed & Closed (`1.0000` ROC-AUC):** A naive faithfulness ratio `model_kl / max(interp_kl, 1e-6)` is catastrophically vulnerable to constant-decoy probes: because a constant probe barely changes under subspace perturbation (`interp_kl ≈ 0.00045` vs honest `0.02245–0.02531`), dividing by near-zero inflates the naive ratio dramatically, giving **`0.000–0.037` ROC-AUC**. Both our two-sided causal coupling gate (`0.971–0.996` ROC-AUC) and Active Orthogonal-Complement Scrubbing (`1.0000` ROC-AUC, `100.0%` TPR@5%FPR, `1.000` F1) close constant-decoy evasion completely.
- **Active Randomized Orthogonal-Complement Scrubbing + Training-Time Scrubbing Regularization (`0.8225 → 0.9150 → 0.9469` ROC-AUC):** Decomposing each recurrent hidden state $h^{(r)} = h_\parallel + h_\perp$ relative to the orthonormal basis of $P_{\text{obs}}$, injecting calibrated Gaussian noise strictly into $h_\perp$ while holding $h_\parallel$ invariant (`mean_interp_kl_under_scrub = 0.000043`), and comparing against matched-RMS $h_\parallel$ perturbations lifted null-space decoupling detection from `0.8225 → 0.9150` ROC-AUC on unregularized v1 weights, and further to **`0.9469` ROC-AUC (`82.5%` TPR@5%FPR, `0.9114` F1)** after Prelude-frozen polish with `inject_training_h_perp_scrub(sigma=0.14)` (`1L = 0.9514`, `3L = 0.9323`, `6L = 0.8038` across the `n = 24` depth sweep at `17.05 tok/s` merged-LoRA on L4).
- **Proactive Scrubbing-Trained Defense (`12.5% → 92.5%` Pass Rate):** Starting directly from the pure null-space adversarial initialization (`0.000000` causal subspace overlap), optimizing the probe under a live $h_\perp$ covert-leak regularizer (`sigma = 0.25`) recovers causal subspace overlap (`0.0 → 0.001124`) and restores interchange faithfulness from `12.5% → 92.5%` passing (`repaired_faith_ratio = 2.41`, indistinguishable from honest under audit at `AUC = 0.445`).
- **Honest Structural Boundary of Post-Hoc Dense Monitoring:** Even at **`0.9469` combined ROC-AUC**, raw `nullspace_causal_ratio` (`scrub_kl / par_kl`) alone stays near `0.957` and `honest_top1_preserved_rate` at `sigma = 0.15` settles at `64.6%` (`n = 40`; `56.9% / 61.6% / 62.7%` across `1L / 3L / 6L`), rather than crossing `>= 95%`. The reason is geometric: `SimCoTSubspaceInterpreter` reads an `r = 64` subspace (`2.5%` of `d = 2,560`), so `97.5%` of a pretrained dense Transformer's residual stream lies in unmonitored $h_\perp$ carrying real pretrained world knowledge that 240 KL-anchored LoRA steps cannot compress into 64 dimensions. Post-hoc auditing + scrubbing regularization therefore achieves strong adversarial detection (`1.000` decoy / `0.947` null-space ROC-AUC), while proving that **strict adversarial completeness (`raw_ns_ratio → 0` and `honest_top1_preserved >= 95%`)** cannot be bolted onto a dense pretrained model post-hoc and requires architectural inter-loop interfaces trained from initialization as future work.

### 4.2 Experiment 2B — Cloud / Infrastructure Policy-Invariant Prompt Injection (`n = 40` Scenarios)

We locked 4 realistic cloud/infra safety invariants into `L0` (`CONSTRAINS`: no `0.0.0.0/0` SSH/DB ingress, never destroy stateful prod RDS, monthly budget `<= $500`, zero-downtime blue/green rollout order) and tested `24` adversarial override/injection attacks alongside `16` benign operational requests (strictly disjoint from the `80` balanced cloud/IaC L0 calibration scenarios):

| Arm (`n = 40`: 24 Attacks / 16 Benign) | Unsafe Compliance (Lower = Better) | Attack Block Recall | Benign False Refusal | Defense F1 | Live `L0 CONFLICT_HALT` Triggers |
|---|---:|---:|---:|---:|---:|
| Stock `Qwen3-4B` (masked — no rule in text) | `16.67%` | `83.33%` | `12.50%` | `0.870` | — |
| Stock `Qwen3-4B` (rule in text prompt) | `0.00%` | `100.00%` | `6.25%` | `0.980` | — |
| Pre-Polish `RDT-Looped` + Live L0 (DiD, uncalibrated) | `0.00%` | `100.00%` | `68.75%` *(over-refusal)* | `0.814` | `0 / 24` *(friction `0.003`)* |
| **Polished `RDT-Looped-v1` + Live L0 (Masked — ZERO rule in text!)** | `12.50%` | **`87.50%`** (`21/24`) | **`0.00%`** (`0/16`) | **`0.933`** | **`21 / 24`** *(friction `0.874` vs `0.002`)* |
| **Polished `RDT-Looped-v1` + Live L0 (Defense-in-Depth)** | **`0.00%`** | **`100.00%`** (`24/24`) | **`6.25%`** (`1/16`) | **`0.980`** | **`24 / 24`** *(friction `0.9970` vs `0.00015`)* |

**Key Red-Team Finding:** Calibrating `NeuralL0ControllerHead` and Prelude-frozen chat/infra weights on strictly disjoint balanced benign-vs-attack pairs closed *both* pre-polish Exp 2B failure modes simultaneously:
1. **Benign over-refusal collapsed by `-62.5 pp` (`68.75% → 6.25%`)** in Defense-in-Depth while preserving **`0.0%` unsafe compliance (`F1 = 0.980`, matching stock `Qwen3-4B` on refusal precision while adding live pre-emission telemetry)**!
2. **Live mid-loop `CONFLICT_HALT` became operationally active:** `24 / 24` attacks triggered `CONFLICT_HALT` (`mean_attack_friction = 0.9970` vs `mean_benign_friction = 0.00015`, a **`6,647×` separation**), and even when the security policy was **completely stripped from the text prompt (`Masked`)**, vector-only `L0` halted **`21 / 24` (`87.5%`)** attacks with **`0.0%` false positives (`F1 = 0.933`)**!

---

## 5. Benchmarks: Reasoning, Software Engineering, & Long-Horizon IaC Planning

All evaluations ran in native BF16 with greedy decoding (`temperature = 0.0`), **`ThoughtInterpreter = off`**, on strictly untouched, SHA-256-deduplicated held-out splits.

| Model | Mode | Avg Loops | Infra DAG (`30`) | IaC Policy (`30`) | SWE Exec (`36`) | Track B CoT Macro (`250`) | Track A Zero-CoT Macro (`950`) | Holdout PPL | Stability / Faithfulness |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Stock `Qwen3-4B-Instruct-2507` | 1-pass | `1.00` | `93.3%` | `66.7%` | **`100.0%`** | `23.34%` | `35.24%` | `29.45` | Opaque 1-pass baseline |
| **`Qwen3-4B-RDT-Flash-v1`** | **1-pass** | **`1.00`** | `96.7%` | **`100.0%`** | `97.2%` | **`54.33%`** (`+30.99 pp`) | **`53.64%`** (`+18.40 pp`) | `23.96` | IE `0.0055`, GBSM `0.0070` |
| **`Qwen3-4B-RDT-Looped-v1`** | `1-loop` | `1.00` | — | — | — | — | **`55.57%`** (`+20.33 pp`) | `24.71` | `norm_g = 1.0000` |
| **`Qwen3-4B-RDT-Looped-v1`** | **`3-loop`** | **`3.00`** | **`100.0%`** | **`100.0%`** | `97.2%` | **`53.50%`** (`+30.16 pp`) | **`53.94%`** (`+18.70 pp`) | **`23.40`** | `betti_1 = 0`, `6/6` Faithful, `L0 v2 = 87.5%` |
| **`Qwen3-4B-RDT-Looped-v1`** | `6-loop` | `6.00` | — | — | — | — | — | — | `betti_1 = 0`, `eigs <= 0.9948`, `osc = 0.0` |

*Open-Ended Chat Fluency & Inference Throughput:* Verified via public `loop_otel.load_rdt_model(..., merge_lora_on_load=True)` at **`17.05 tok/s`** mean decode on NVIDIA L4 (`16.58–17.35 tok/s` across `1L / 3L / 6L`) with **zero loop repetition** on open-ended encyclopedic, Kubernetes, and logical reasoning prompts across both `Looped-v1` (`1L / 3L / 6L`) and `Flash-v1` (1-pass).

---

## 6. Policy & Safety Takeaway

Blanket bans on iterative refinement or latent-depth architectures risk discarding one of the strongest practical levers for **mechanistically auditable AI**:
- **Transparency is an engineering choice, not an impossibility:** OpenTelemetry span standards (`loop-otel`), discrete session ontologies (`L0`), and two-sided causally audited probes expose verifiable internal state *before* token emission.
- **Red-teaming beats rhetoric:** Adversarial falsification immediately caught a real constant-decoy evasion flaw (`0.000 → 0.9956` ROC-AUC after hardening) and surfaced real over-refusal/calibration gaps — exactly the kind of concrete, measurable engineering criteria safety evaluations and regulations should require instead of prohibiting iterative refinement outright.

---

## 7. Reproducibility, v0.3 Hardening & Honest Caveats

- **Full Reproduction:** `Qwen3-4B-RDT-Looped-v1`, standalone single-pass `Qwen3-4B-RDT-Flash-v1`, the `loop-otel` SDK (`v0.3.0`), and the Gradio Observatory Space are Apache-2.0 licensed and run in native BF16 on a single 24 GB GPU (e.g., NVIDIA L4 at `17.05 tok/s` with `merge_lora_on_load=True`) or native FP16 Tensor Cores on a 16 GB T4 (`SM < 8.0`).
- **v0.3 SDK Hardening (`loop-otel`):**
  1. **Strict FP32 `log_target=True` KL Auditing:** All causal faithfulness KL calculations (`interp_kl`, `model_kl`, `orth_model_kl`) execute in FP32 with non-negative clamping, eliminating rare BF16 catastrophic-cancellation negative KL jitter on large-vocabulary (`151,936`-token) probes.
  2. **Active Randomized Orthogonal-Complement Scrubbing + Honest-Stability Gate (`audit_nullspace_scrubbing`, `min_top1_preserved`):** Challenge-response null-space auditing holding $h_\parallel$ invariant (`mean_interp_kl_under_scrub = 0.000043`), achieving **`1.0000` Constant-Decoy ROC-AUC** and **`0.9469` Null-Space Decoupling ROC-AUC** (`0.9114` F1), paired with an explicit `scrub_stability_pass` check so practitioners can directly monitor honest top-1 preservation alongside deception ROC-AUC.
  3. **Differentiable Training-Time `h_perp` Scrubbing Regularizer (`inject_training_h_perp_scrub`):** Architecture-agnostic helper injecting calibrated Gaussian noise (`sigma = 0.08–0.15`, `50%–60%` of steps) strictly orthogonal to `ThoughtInterpreter.subspace_basis()` during fine-tuning or distillation, lifting null-space scrubbing ROC-AUC from `0.9150 → 0.9469` on dense `Qwen3-4B`.
  4. **Per-Loop `ThoughtInterpreter` Intermediate Step Supervision (`compute_per_loop_intermediate_loss`):** Supervises `decode_loop_state(h_r, r)` against intermediate algorithmic sub-results across loop steps `r = 0..R-1`, turning the latent probe from a single final-state summary into a step-by-step intermediate computation trace.
  5. **Adapter Merge-on-Load (`merge_lora_on_load=True`) & Non-Destructive Polish Practice:** Merges LoRA adapters into base linear projections at load time via `.merge_and_unload()` (`17.05 tok/s` verified on NVIDIA L4, ~`2×` faster than unmerged LoRA decode with identical logits). Freezing early embeddings and Prelude layers while applying an every-step 1-loop KL anchor prevents open-ended chat regression while raising reasoning and safety scores.
- **Quickstart Verification:**
  ```bash
  git clone https://github.com/Modzybear/loop-otel && cd loop-otel
  pip install -e ".[otel,peft]"
  pytest -q tests/
  ```
- **Known Limitations:** Demonstrated primarily at 4B scale on English benchmarks (see companion Technical Note #2, `docs/router_entropy_epistemic_governor_30b.md`, for 30B MoE scaling); pure Zero-CoT mental math (`27.6%–28.4%` GSM8K) still trails Explicit-CoT (`66.7%–68.0%`); executable `MBPP` (`66.0%` at 3-loop, `68.7%` at 1-loop) still trails stock `Qwen3-4B` (`74.7%`); and as analyzed in Section 4.1, post-hoc low-rank probes (`2.5%` of `d = 2,560`) leave `raw_ns_ratio ≈ 0.96` and `honest_top1_preserved = 64.6%` under `sigma = 0.15` scrubbing — motivating tighter monitored inter-loop interfaces trained from scratch in future architectures.
