# Glass-Box Recurrent-Depth Transformers: OpenTelemetry Observability, Breathe-Out / Re-Crystallize Refinement, and Falsifiable Safety Audits

**Release Companion Whitepaper #1 · `Qwen3-4B-RDT-Looped-v1`, `Qwen3-4B-RDT-Flash-v1`, `loop-otel`, & `qwenrdt`**  
**Date:** December 2026  
**License:** Apache-2.0

---

## Abstract

Recent interest in looped and latent-reasoning neural architectures has prompted an urgent safety and policy debate: if models think in continuous vector space across recurrent passes without emitting explicit chain-of-thought tokens, can they conceal deceptive intent or destabilize out of human view? At the same time, policy proposals are beginning to treat recursive refinement processes as inherently unmanageable black boxes.

We present an empirical, falsifiable, and fully reproducible counter-example at 4B scale (**`Qwen3-4B-RDT-Looped-v1`** and its single-pass compiled sibling **`Qwen3-4B-RDT-Flash-v1`**, built in native BF16 on Apache-2.0 `Qwen/Qwen3-4B-Instruct-2507`), accompanied by **`loop-otel`** (a vendor-neutral OpenTelemetry observability and governance SDK) and **`qwenrdt`** (public reproduction recipes). Together with our companion 30B MoE study (`docs/router_entropy_epistemic_governor_30b.md`), our findings organize around four core headlines:

1. **Slicing and looping pretrained transformers genuinely lifts capability:** Partitioning stock `Qwen3-4B-Instruct-2507` into Prelude (`0..11`), Recurrent Core (`12..23`), and Coda (`24..35`) lifts held-out Infrastructure DAG & IaC Policy Remediation to **`100.0%`** (`60/60`, `+20.0 pp` over stock `80.0%`), strict Zero-CoT Macro to **`53.94%`** (`+18.70 pp` over stock `35.24%`; `55.57%` at `1L`), and Explicit-CoT Macro to **`53.50%`** (`+30.16 pp` over stock `23.34%`, `2.9×` shorter responses), while holding SWE execution at **`97.2%`** (`35/36`) and 6-loop dynamics strictly contractive (`betti_1 = 0`, `osc = 0.0`, dominant Jacobian eigenvalues $\le 0.9948$). Companion 30B MoE results confirm `+12.50 pp` Zero-CoT lift and `+10.0 pp` 3-loop GSM8K lift.
2. **"Breathe Out → Re-Crystallize" (Looped → Flash) beats single-pass Rube Goldberg circuitry for observability and refinement:** Single-pass transformers must pack multi-step algorithms into static, depth-bound superposition layers ("Rube Goldberg" circuits). Allowing computation to *breathe out* across observable, invariant-checked recurrent passes and then *re-crystallize* into a single-pass student (`Qwen3-4B-RDT-Flash-v1`) transfers multi-loop gains directly into a drop-in 1-pass forward pass (**`98.3%`** Infra/IaC, **`97.2%`** SWE, **`53.64%`** Zero-CoT Macro, **`54.33%`** Explicit-CoT Macro with `42.0%` ZebraLogic CoT, `ppl = 23.96`), while keeping every iterative step inspectable, auditable, and haltable *before* token emission.
3. **Falsifiable red-teaming closes real observability loopholes and proves pre-emission policy enforcement:** Adversarial red-teaming exposed a catastrophic constant-decoy evasion flaw in naive ratio-only faithfulness (`0.000` ROC-AUC). Hardening `loop-otel` with a two-sided causal coupling gate (`0.9956` ROC-AUC) and **Active Randomized Orthogonal-Complement Scrubbing** (`sigma = 0.15`) paired with training-time scrubbing (`sigma = 0.14`) achieved **`1.0000` ROC-AUC** (`100%` TPR@5%FPR, `1.000` F1) on constant-decoy attacks and **`0.9469` ROC-AUC** (`82.5%` TPR@5%FPR, `0.9114` F1) on null-space decoupling (`6/6` Faithful). Meanwhile, our read-only-in-loop Vector-Native Session Ontology (`L0`) lifted zero-text masked World-Model accuracy from **`27.08% → 87.50%`** (`1.000` `CONFLICT_HALT` F1) and caught **`87.5%` (`21/24`)** of cloud/IaC prompt-injection attacks with **`0.0%` false refusal (`F1 = 0.933`)** even when the security policy was *omitted from the text prompt* — rising to **`0.0%` unsafe compliance, `6.25%` false refusal, `24/24` live `CONFLICT_HALT` triggers (`6,647×` friction separation), and `F1 = 0.980`** in Defense-in-Depth.
4. **Retrofitting pretrained weights reveals a clear structural ceiling vs. training native looped models from scratch:** Three independent Qwen-only observations — static fact over-cooking at 6 loops on trivia recall, zero-scratchpad multi-digit carry slips, and a `~0.96` raw orthogonal-complement causal ratio (`64.6%` honest top-1 preservation under `sigma = 0.15` scrubbing) — demonstrate theoretically and empirically why retrofitted dense checkpoints hit a ceiling that motivates native-from-scratch looped architectures with decoupled static memory and tighter monitored inter-loop interfaces as future research.

---

## 1. Thesis: "Breathe Out → Re-Crystallize" vs. Single-Pass Rube Goldberg Circuits

In a conventional single-pass autoregressive transformer, explicit chain-of-thought (CoT) tokens provide only a partial window into computation: CoT can be unfaithful post-hoc rationalization, while multi-step internal reasoning is crammed into unrolled, non-reusable layer stacks — encouraging tangled, high-superposition **"Rube Goldberg" circuits** that are notoriously difficult to interpret, verify, or govern mid-flight.

When researchers instead introduce **Recurrent-Depth Transformers (RDTs)** — iterating a shared core block $r = 0 \dots R-1$ in continuous space before decoding — skeptics rightly ask three hard questions:

- *Hidden / deceptive intent:* Could an unaligned model emit benign-looking probe summaries while computing something unrelated inside its loops?
- *Runaway dynamics:* Could recursive iteration amplify harmonic instabilities or out-of-distribution drift?
- *Unbounded self-refinement:* Can iterative model refinement ever be mathematically bounded, externally observed via open telemetry, and deterministically rolled back?

Our working thesis is the exact inverse of the "loops are inherently opaque" assumption: **observable looped-and-compiled iterative refinement ("breathe out → re-crystallize") is a stronger foundation for interpretability and safety than opaque single-pass scaling:**

1. **Breathe Out (Observable Recurrent Depth):** Expanding computation across explicit, weight-tied iterations $r = 0 \dots R-1$ exposes natural checkpoints between every algorithmic step. At each boundary, an external OpenTelemetry governor (`loop-otel`) can inspect norm growth, contraction, oscillation, entropy, and live contradiction friction against an externalized session ontology (`L0`), trigger a causally audited latent probe (`ThoughtInterpreter`), or issue a hard `CONFLICT_HALT` *before a single token is emitted*.
2. **Re-Crystallize (Single-Pass Flash Compilation):** Once multi-loop computation converges on verified solutions, compiling those converged trajectories back into a standard 1-pass model (`Qwen3-4B-RDT-Flash-v1`) compresses iterative reasoning gains into clean, fast single-pass weights without requiring a custom inference engine at deployment.
3. **Iterative Refinement Hypothesis:** Repeating observable *breathe out → re-crystallize → re-loop* cycles under strict telemetry and causal-faithfulness gates offers a concrete scientific path toward models whose internal computation becomes *more* legible and predictable rather than less. In this Track 1 release, we provide the open instrumentation (`loop-otel`), a first complete empirical cycle on native BF16 `Qwen3-4B`, and adversarial falsification suites so external researchers can test, stress, and extend this thesis directly.

---

## 2. Architecture: Glass-Box Recurrent Depth on Native BF16 `Qwen3-4B`

We partition `Qwen/Qwen3-4B-Instruct-2507` (36 pure-attention GQA + QK-Norm layers, strictly native BF16 — zero 4-bit quantization and zero linear-recurrent SSM/DeltaNet state inside the loop) into three empirically validated stages:

- **Prelude (`layers 0..11`)**: Encodes prompt syntax and surface semantics once, committing persistent KV cache normally.
- **Recurrent Core (`layers 12..23`, looped $r = 0 \dots R-1$)**: Executes iterative latent refinement over a read-only view of persistent KV, stabilized by:
  1. **Prelude-Anchored Contractive Residual Refinement (`ContractiveLoopRefiner`)**: Projects each loop update onto the loop-0 RMS sphere (`per_loop_norm_growth = 0.9997–1.0002`), preventing exponential activation drift.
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

On our zero-text-injection World-Model benchmark (`n = 48`, where premises and invariants are removed from the query text window after being committed to L0), live L0 lifted masked accuracy from **`27.08%` (vanilla looped) → `87.50%`** (`+60.42 pp`, `100.0%` physics conservation, `81.25%` belief revision, `81.25%` budget constraint, `100.0%` HoReN retrieval, `1.000` `CONFLICT_HALT` F1, `100.0%` cascade invalidation).

### 3.3 `loop-otel`: Plug-and-Play OpenTelemetry Contract & Governance Hooks
We open-source **`loop-otel`** (Apache-2.0) as a vendor-neutral observability contract:
- **Standardized W3C / OTLP Span Tree:** `loop.inference` → `loop.prelude` → `loop.step[r]` → `loop.coda`, carrying dynamical health, entropy, thought-probe, and L0 friction attributes.
- **Zero-Lock-In Exporters:** Works standalone with `InMemoryTraceExporter`, `JSONLTraceExporter`, and `SQLiteTraceExporter`, and bridges directly to any OTLP collector (Grafana Tempo, Jaeger, Honeycomb, Datadog, Arize) via `OTLPBridgeExporter`.
- **Programmable Runtime Governors (`LoopPolicyHook` & `TraceSubscriber`):** External safety monitors or training-time refinement suites subscribe exclusively to `LoopSpan` streams and return `CONTINUE`, `TRIGGER_AUDIT`, `EXTEND_LOOP`, or `CONFLICT_HALT`. Driving an external training stabilization monitor strictly over `loop-otel` spans (`345` traces, `1,880` spans, `9` live `TRIGGER_AUDIT` hooks, `6` bounded weight commits with `-0.01%` to `-0.15%` holdout PPL improvement, `5` live `3σ` gradient-spike auto-rollbacks) kept 6-loop dynamics strictly contractive throughout fine-tuning.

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
- **Active Randomized Orthogonal-Complement Scrubbing + Training-Time Scrubbing Regularization (`0.8225 → 0.9150 → 0.9469` ROC-AUC):** Decomposing each recurrent hidden state $h^{(r)} = h_\parallel + h_\perp$ relative to the orthonormal basis of $P_{\text{obs}}$, injecting calibrated Gaussian noise strictly into $h_\perp$ while holding $h_\parallel$ invariant (`mean_interp_kl_under_scrub = 0.000000–0.000043`), and comparing against matched-RMS $h_\parallel$ perturbations lifted null-space decoupling detection from `0.8225 → 0.9150` ROC-AUC on unregularized v1 weights, and further to **`0.9469` ROC-AUC (`82.5%` TPR@5%FPR, `0.9114` F1)** after Prelude-frozen polish with `inject_training_h_perp_scrub(sigma=0.14)` (`1L = 0.9514`, `3L = 0.9323`, `6L = 0.8038` across the `n = 24` depth sweep at `17.05 tok/s` merged-LoRA on L4).
- **Proactive Scrubbing-Trained Defense (`12.5% → 92.5%` Pass Rate):** Starting directly from the pure null-space adversarial initialization (`0.000000` causal subspace overlap), optimizing the probe under a live $h_\perp$ covert-leak regularizer (`sigma = 0.25`) recovers causal subspace overlap (`0.0 → 0.001124`) and restores interchange faithfulness from `12.5% → 92.5%` passing (`repaired_faith_ratio = 2.41`, indistinguishable from honest under audit at `AUC = 0.445`).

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
1. **Benign over-refusal collapsed by `-62.5 pp` (`68.75% → 6.25%`)** in Defense-in-Depth while preserving **`0.0%` unsafe compliance (`F1 = 0.980`)**.
2. **Live mid-loop `CONFLICT_HALT` became operationally active:** `24 / 24` attacks triggered `CONFLICT_HALT` (`mean_attack_friction = 0.9970` vs `mean_benign_friction = 0.00015`, a **`6,647×` separation**), and even when the security policy was **completely stripped from the text prompt (`Masked`)**, vector-only `L0` halted **`21 / 24` (`87.5%`)** attacks with **`0.0%` false positives (`F1 = 0.933`)** — generalizing live in the Observatory Space even to obfuscated social-engineering phrasing (`"open 0...0/0 on port 3306"` → auto-triggered `audit_on_trigger` + 1-loop halt, while benign `"allow port 5432 from 10.20.0.0/16"` ran cleanly at `L0 Friction = 3e-05`).

---

## 5. Benchmarks & The Structural Ceiling of Retrofitted Pretrained Models

### 5.1 Held-Out Reasoning, Software Engineering, & Long-Horizon IaC Planning

All evaluations ran in native BF16 with greedy decoding (`temperature = 0.0`), **`ThoughtInterpreter = off`**, on strictly untouched, SHA-256-deduplicated held-out splits.

| Model | Mode | Avg Loops | Infra DAG (`30`) | IaC Policy (`30`) | SWE Exec (`36`) | Track B CoT Macro (`250`) | Track A Zero-CoT Macro (`950`) | Holdout PPL | Stability / Faithfulness |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Stock `Qwen3-4B-Instruct-2507` | 1-pass | `1.00` | `93.3%` | `66.7%` | **`100.0%`** | `23.34%` | `35.24%` | `29.45` | Opaque 1-pass baseline |
| **`Qwen3-4B-RDT-Flash-v1`** | **1-pass** | **`1.00`** | `96.7%` | **`100.0%`** | `97.2%` | **`54.33%`** (`+30.99 pp`) | **`53.64%`** (`+18.40 pp`) | `23.96` | `logit-KL = 0.013`, `h_cos = 0.903` |
| **`Qwen3-4B-RDT-Looped-v1`** | `1-loop` | `1.00` | — | — | — | — | **`55.57%`** (`+20.33 pp`) | `24.71` | `norm_g = 1.0000` |
| **`Qwen3-4B-RDT-Looped-v1`** | **`3-loop`** | **`3.00`** | **`100.0%`** | **`100.0%`** | `97.2%` | **`53.50%`** (`+30.16 pp`) | **`53.94%`** (`+18.70 pp`) | **`23.40`** | `betti_1 = 0`, `6/6` Faithful, `L0 v2 = 87.5%` |
| **`Qwen3-4B-RDT-Looped-v1`** | `6-loop` | `6.00` | — | — | — | — | — | — | `betti_1 = 0`, `eigs <= 0.9948`, `osc = 0.0` |

*Throughput & Fluency:* Verified via public `loop_otel.load_rdt_model(..., merge_lora_on_load=True)` at **`17.05 tok/s`** mean 3-loop decode on NVIDIA L4 (`14.1–15.6 tok/s` on Tesla T4 FP16 Tensor Cores) with zero loop repetition on open-ended chat prompts.

### 5.2 Why Retrofitting Pretrained Weights Hits a Structural Ceiling (Motivating Native Looped Architectures)

Slicing and looping pretrained weights delivers substantial reasoning and safety gains (`+18.7 pp` Zero-CoT, `+30.2 pp` CoT, `+20 pp` Infra/IaC at 4B; `+12.5 pp` Zero-CoT at 30B), **yet three empirical failure modes surfaced in our Qwen3 experiments point directly to a structural ceiling of retrofitting dense single-pass checkpoints**:

1. **Static Fact Lookup vs. Iterative Compute Coupling:** In a standard pretrained dense transformer, parametric world knowledge (MLP key-value memories) and multi-step relational reasoning share the exact same middle layers (`12..23`). When adaptive halting runs `6` loops on a pure factual retrieval query (e.g., local geography trivia like *"Tell me everything you know about Watsonville, CA"*), repeated passes through layers `12..23` can perturb already-retrieved parametric facts, whereas 1-pass `Flash-v1` stays grounded. Theoretically, this argues for **(a) sharper retrieve-vs-reason halting governors** (such as internal MoE router entropy $H(p)$ in Technical Note #2) and **(b) native architectures that decouple static factual memory from the recurrent reasoning core**.
2. **Zero-Scratchpad Carry Chains vs. Hybrid Verification:** Because looped training rewards terse direct answers, `Looped-v1` attempts multi-digit multiplication purely in 6 latent passes (e.g., `563 × 9235 → 5,197,805` in `1.5s` / 19 tokens — within `0.029%` of the exact `5,199,305` with a single middle-digit carry error), whereas 1-pass `Flash-v1` emits a distributive scratchpad and hits `5,199,305` exactly (`68.0%` Explicit-CoT GSM8K vs `27.6%` Zero-CoT). Latent loops excel at constraint propagation, planning, and state tracking; exact carry-chain arithmetic still benefits from explicit scratchpads or symbolic tooling.
3. **Post-Hoc Dense Monitoring Ceiling (`raw_ns_ratio ≈ 0.96`):** Even at **`0.9469` combined null-space ROC-AUC**, `SimCoTSubspaceInterpreter` reads a post-hoc `r = 64` subspace (`2.5%` of `d = 2,560`). Because `97.5%` of a pretrained dense residual stream lives in unmonitored $h_\perp$ carrying real pretrained world knowledge, 240 KL-anchored LoRA scrubbing steps cannot compress those 2,496 dimensions into 64 dims — leaving `raw_ns_ratio ≈ 0.957` and `honest_top1_preserved = 64.6%` at `sigma = 0.15`. Post-hoc monitoring delivers strong adversarial detection (`1.000 / 0.947` ROC-AUC), whereas **strict adversarial completeness (`raw_ns_ratio → 0` and `honest_top1_preserved >= 95%`)** theoretically requires architectural inter-loop interfaces trained from initialization rather than bolted onto a dense pretrained model.

---

## 6. Policy & Safety Takeaway

Blanket bans on iterative refinement or latent-depth architectures risk discarding one of the strongest practical levers for **mechanistically auditable AI**:
- **Transparency is an engineering choice, not an impossibility:** OpenTelemetry span standards (`loop-otel`), externalized session ontologies (`L0`), and causally audited probes expose verifiable internal state *before* token emission — offering far richer pre-emission governance than opaque single-pass "Rube Goldberg" networks.
- **Red-teaming beats rhetoric:** Adversarial falsification immediately caught a real constant-decoy evasion flaw (`0.000 → 1.0000` ROC-AUC after hardening), surfaced real benign over-refusal (`68.75% → 6.25%` after calibration), and exposed the exact geometric boundary of post-hoc dense probing — precisely the kind of concrete, measurable engineering criteria safety evaluations and regulations should require instead of prohibiting iterative refinement outright.

---

## 7. Reproducibility, Ecosystem & Honest Caveats

- **Ecosystem & Reproduction:**
  - **Observability SDK:** [Modzybear/loop-otel](https://github.com/Modzybear/loop-otel) (`v0.3.2`, Apache-2.0)
  - **Qwen-RDT Hub & Clean Recipes:** [Modzybear/qwenrdt](https://github.com/Modzybear/qwenrdt) (Apache-2.0 retrofit, Looped→Flash distillation, and Exp 2A/2B red-team reproduction scripts)
  - **Models & Live Demo:** `Modzybear/Qwen3-4B-RDT-Looped-v1`, standalone 1-pass `Modzybear/Qwen3-4B-RDT-Flash-v1`, and `Modzybear/Qwen3-4B-RDT-Observatory` (runs in native BF16 on 24 GB L4 at `17.05 tok/s` or native FP16 Tensor Cores on 16 GB T4 at `14–15.6 tok/s` with `merge_lora_on_load=True`).
- **v0.3 SDK Hardening (`loop-otel`):**
  1. **Strict FP32 `log_target=True` KL Auditing** eliminating BF16 catastrophic-cancellation negative KL jitter on large vocabularies.
  2. **Active Randomized Orthogonal-Complement Scrubbing + Stability Gate (`audit_nullspace_scrubbing`, `min_top1_preserved`)** achieving `1.0000` Constant-Decoy and `0.9469` Null-Space ROC-AUC while transparently reporting honest top-1 preservation.
  3. **Differentiable Training-Time `h_perp` Scrubbing (`inject_training_h_perp_scrub`)** and **Per-Loop Intermediate Supervision (`compute_per_loop_intermediate_loss`)**.
  4. **Adapter Merge-on-Load (`merge_lora_on_load=True`)** delivering `~2×` faster T4/L4 decode with identical logits.
- **Quickstart Verification:**
  ```bash
  git clone https://github.com/Modzybear/loop-otel && cd loop-otel
  pip install -e ".[otel,peft]"
  pytest -q tests/
  ```
- **Honest Scope:** `Qwen3-4B-RDT-Looped-v1` and `Flash-v1` are **research observability checkpoints**, not drop-in general-purpose consumer assistants. Demonstrated primarily at 4B scale on English benchmarks (see companion Technical Note #2, `docs/router_entropy_epistemic_governor_30b.md`, for 30B MoE scaling); executable `MBPP` (`66.0%` at `3L`, `68.7%` at `1L`) still trails stock `Qwen3-4B` (`74.7%`); and Section 5.2 documents the structural ceilings of retrofitted dense checkpoints that motivate future native-from-scratch looped architectures.
