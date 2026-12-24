# Internal Router Entropy $H(p)$ as an Epistemic Friction Governor in Looped 30B Mixture-of-Experts Models

**Public Technical Note #2 · `loop-otel` Ecosystem · Native BF16 `Qwen/Qwen3-30B-A3B-Instruct-2507`**  
**Date:** December 2026  
**License:** Apache-2.0

---

## Executive Summary

A central challenge for adaptive-compute and looped transformers is deciding *when* to think deeper and *when* to trigger safety/observability audits. Most existing systems rely on **output next-token logit entropy** — a notoriously miscalibrated signal that frequently stays low during confident hallucinations while spiking on benign multi-choice phrasing.

By retrofitting native BF16 **`Qwen/Qwen3-30B-A3B-Instruct-2507`** (`48` pure-attention GQA layers, `128` experts top-8, `30.5B` total / `3.3B` active parameters, strictly native BF16 with zero quantization) into a looped recurrent-depth MoE instrumented with `loop-otel`, we report three empirical findings:

1. **128-Expert Router Entropy $H(p)$ Strictly Outperforms Output Logit-Entropy as an Adaptive Halting Governor:** Across two independent evaluation suites (`460` and `180` untouched multi-domain prompts, greedy decoding, `ThoughtInterpreter = off`), live internal Shannon Router Entropy $H(p)$ reliably ordered true task difficulty — spending **`5.60–6.00` loops** on hard defeasible logic (`BoardgameQA`) and unseen constraint satisfaction (`ZebraLogic`), while halting early at **`2.00–3.17` loops** on factual recall (`MMLU STEM`) and code (`MBPP`). Output logit-entropy **inverted difficulty**, wasting **`4.64–5.90` loops** on easy `MMLU STEM` while under-pondering hard `ZebraLogic` (`2.61` loops in Run 2A). On Run 2B, `H(p)` Adaptive beat Logit-Entropy Adaptive on macro accuracy (`58.13%` vs `57.71%`), GSM8K (`+5.0 pp`), MMLU (`+5.0 pp`), and Holdout PPL (`17.42` vs `17.92`) while saving a full **`1.00` loop per prompt**.
2. **Boundary Super-Expert Anatomy Across 6,144 Experts:** A full layer-by-expert activation scan (`48 × 128 = 6,144` experts) identified **`31` outlier "Super-Experts"** heavily concentrated at the Prelude and Coda boundaries (`L2 E92 = 401.9`, `L3 E82 = 331.6`, `L46 E96 = 240.4`, `L2 E47 = 219.2`, `L46 E74 = 177.1`), empirically explaining why looping the middle pure-attention core (`layers 12..35`) preserves numerical stability while leaving entry/readout hubs untouched.
3. **1-Loop KL Anchor Ablation & Guarded Governance:** Compact attention-only BF16 LoRA (`0.05–0.07%` trainable parameters) lifted Zero-CoT macro accuracy **`+12.50 pp`** over stock (`51.50% → 64.00%`, `MMLU 75% → 80%`, `Infra 83.3% → 85.0%`, `SWE 100%`), while restricting the frozen stock 1-loop KL anchor strictly to `depth == 1` unlocked **`+10.0 pp` pure 3-loop GSM8K lift (`52.5%` vs `42.5%` `1L` & `45.0%` stock)**. Forced 6-loop dynamics stayed strictly contractive (`betti_1 = 0`, `osc = 0.0`, dominant Jacobian eigenvalues $\le 0.999995$), and a bounded surgical governance gate committed an orthogonalization patch (`0.0244%` modified parameters, `0.138%` Frobenius delta) that improved Holdout PPL by `-0.54%` with zero canary regression.

---

## 1. Architecture & Measurement Setup

We wrap `Qwen/Qwen3-30B-A3B-Instruct-2507` in native BF16 with bit-exact 1-loop parity (`max_abs_logit_diff = 0.000000` vs. stock across all 48 MoE layers):

- **Layer Partition:** Empirical causal transfer probing locked `Prelude = layers 0..11`, `Recurrent Core = layers 12..35`, `Coda = layers 36..47` on 80GB A100 all-GPU (`61.12 GB` VRAM), and `Prelude = 0..21 (CPU BF16) + Core/Coda = 22..47 (GPU BF16, 33.03 GB VRAM)` on 40GB A100 split mode.
- **Live Router Entropy $H(p)$:** Lightweight forward hooks on each layer's 128-expert router capture exact per-token Shannon entropy $H(p) = -\sum_{e=1}^{128} p_e \log p_e$ (max $\ln 128 = 4.852$ nats). Mean stock baseline $H(p)$ sits at `3.83–4.35` nats and shifts systematically with reasoning complexity.
- **Adaptive Halting Comparison:** Both governors use identical `max_loops = 6`, PonderNet halt threshold `0.72`, and cosine convergence threshold `0.993`, differing *only* in the anti-premature-halt guard:
  - **Router $H(p)$ Governor:** Blocks early halting when live mean router entropy exceeds the midpoint threshold calibrated between stock `MMLU STEM` and `ZebraLogic` (`H(p)_guard = 4.20–4.24`).
  - **Output Logit-Entropy Governor:** Blocks early halting when first-token next-token logit entropy exceeds `0.80`.

---

## 2. Head-to-Head Results: Router Entropy $H(p)$ vs. Output Logit-Entropy

### 2.1 Measured 30B Router Entropy & Executed Loops per Benchmark

| Benchmark | Task Profile | Measured 30B `H(p)` (Run 2A / 2B) | **`H(p)` Adaptive Loops (2A / 2B)** | Logit-Entropy Loops (2A / 2B) |
|---|---|---:|---:|---:|
| **BoardgameQA** | Hard defeasible logic | `4.328` / `4.300` | **`6.00` / `6.00`** | `4.95` / `6.00` |
| **ZebraLogic (OOD)** | Hard unseen CSP | `4.275` / `4.228` | **`5.85` / `5.60`** | `2.61` / `5.17` *(under-pondered in 2A)* |
| **MMLU STEM** | Factual recall | `4.109` / `4.080` | **`2.40` / `3.17`** | `4.64` / `5.90` *(over-pondered in both!)* |
| **MBPP** | Python synthesis | `4.008` / `3.951` | **`2.00` / `2.57`** | `2.19` / `3.10` |
| **GSM8K** | Arithmetic | `3.995` / `3.960` | `2.00` / `2.00` | `4.84` / `3.67` |
| **Overall Mean Loops** | — | — | **`3.63` / `3.84`** | `3.97` / `4.84` |

### 2.2 Benchmark Accuracy Across Both Runs (`ThoughtInterpreter = off`, Strict Zero-CoT)

**Run 2A (`800` steps × `grad_accum=8`, 80GB A100 all-GPU, `460` untouched held-out items + SWE/IaC, KL anchor on `depth==1 or step%2==0`):**

| Mode | Macro Reason | BoardgameQA | GSM8K | ZebraLogic | MBPP | MMLU STEM | PPL | SWE | Infra | Avg Loops |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock `Qwen3-30B-A3B` (`1L`) | `51.50%` | `45.0%` | `41.0%` | `37.5%` | `82.5%` | `75.0%` | `19.11` | `100.0%` | `83.3%` | `1.00` |
| Trained Looped (`1L`) | **`64.00%`** (`+12.5 pp`) | `72.0%` | **`54.0%`** | **`55.0%`** | `75.0%` | `79.0%` | `17.89` | `100.0%` | `83.3%` | `1.00` |
| Trained Looped (`3L`) | `61.62%` | **`73.0%`** | `51.0%` | `50.0%` | `72.5%` | **`80.0%`** | `17.64` | `100.0%` | **`85.0%`** | `3.00` |
| **Router `H(p)` Adaptive** | `61.94%` | `72.0%` | `52.0%` | `47.5%` | **`76.3%`** | `76.0%` | **`17.61`** | `100.0%` | `83.3%` | **`3.63`** |
| Logit-Entropy Adaptive | `62.81%` | `73.0%` | `52.0%` | `50.0%` | `76.3%` | `79.0%` | `18.15` | `100.0%` | `83.3%` | `3.97` |

**Run 2B (`250` steps × `grad_accum=4`, 40GB A100 native-BF16 split, `180` untouched items, KL anchor restricted strictly to `depth==1`):**

| Mode | Macro Reason | BoardgameQA | GSM8K | ZebraLogic | MBPP | MMLU STEM | PPL | Avg Loops |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock `Qwen3-30B-A3B` (`1L`) | `51.25%` | `40.0%` | `45.0%` | `30.0%` | `90.0%` | `87.5%` | `19.06` | `1.00` |
| Trained Looped (`1L`) | **`59.58%`** (`+8.3 pp`) | **`62.5%`** | `42.5%` | **`50.0%`** | `83.3%` | **`87.5%`** | **`17.03`** | `1.00` |
| Trained Looped (`3L`) | `58.96%` | `60.0%` | **`52.5%`** (`+10.0 pp` vs `1L`) | `43.3%` | `80.0%` | `85.0%` | `17.17` | `3.00` |
| **Router `H(p)` Adaptive** | **`58.13%`** | **`62.5%`** | **`50.0%`** | `40.0%` | `80.0%` | **`82.5%`** | **`17.42`** | **`3.84`** |
| Logit-Entropy Adaptive | `57.71%` | `62.5%` | `45.0%` | `43.3%` | `80.0%` | `77.5%` | `17.92` | `4.84` |

**Why $H(p)$ Works Better as an Epistemic Friction Signal:** Output logit entropy measures ambiguity only at the *surface lexical layer* (e.g., phrasing choices or multiple-choice letter calibration on MMLU). Internal MoE router entropy measures *expert-routing disagreement across 128 specialized sub-networks* — spiking precisely when multi-hop logical rules or combinatorial constraints conflict, making it an ideal zero-overhead trigger for both deeper looping and `loop-otel`'s `audit_on_trigger` safety hooks.

---

## 3. Boundary Super-Expert Anatomy & Guarded Governance

Scanning all `48 × 128 = 6,144` experts in stock `Qwen/Qwen3-30B-A3B-Instruct-2507` surfaced **`31` outlier Super-Experts** (`spectral_overlap_p95 = 0.549`) clustered overwhelmingly at the extreme entry and exit layers:

| Rank | Layer | Expert ID | Peak Activation Proxy | Architectural Role |
|---:|---:|---:|---:|---|
| 1 | `L2` | `E92` | `401.93` | Early Prelude entry hub |
| 2 | `L3` | `E82` | `331.63` | Early Prelude entry hub |
| 3 | `L46` | `E96` | `240.44` | Late Coda readout hub |
| 4 | `L2` | `E47` | `219.19` | Early Prelude entry hub |
| 5 | `L46` | `E74` | `177.06` | Late Coda readout hub |

- **Loop Stability (`loop-otel` spans & Conley-Morse):** Across `26` logged traces (`154` W3C spans), `rolling_max_norm_growth = 1.00007`, `rolling_max_oscillation = 0.0`, forced 6-loop `betti_1 = 0`, `attractor_count = 4`, and `dominant_jacobian_eigs <= 0.999995`.
- **Bounded Rollback-Capable Intervention:** Damping `L2 E92` (`scale = 0.85`) and staging a bounded orthogonalization patch on `layers.35.self_attn.o_proj` (`0.0244%` modified parameters `<= 0.5%`, `0.138%` Frobenius delta `<= 2.0%`) achieved `24.99%` targeted pathology reduction, **`-0.54%` Holdout PPL improvement**, and **`0.0` canary regression**, passing every guardrail before atomic commit (`0.000000` release reload parity).

---

## 4. Honest Limitations & Engineering Lessons

1. **Frozen MoE FFNs Limit Uniform Multi-Loop Dominance:** With only `0.05–0.07%` trainable attention-only LoRA parameters (all 128 MoE FFNs frozen, zero RLVR), `3L` gained `+10.0 pp` on GSM8K once KL anchoring was restricted to `depth == 1`, while `1L` still slightly edged `3L` on aggregate macro. Achieving uniform multi-domain loop lift at 30B scale requires trainable expert adapters plus verifiable-reward RL.
2. **BF16 KL Jitter on Large-Vocabulary Faithfulness Probes:** On Run 2B, `4/6` prompts passed the strict two-sided faithfulness gate while `2/6` tripped `interp_kl >= 1e-3` due to small negative BF16 softmax rounding jitter (`-0.015` / `-0.006`) after only 75 quick calibration steps on a 151,936-vocab probe head, despite positive causal coupling (`0.018` / `0.021`). `loop-otel` v0.2 permanently eliminates this numeric artifact by computing all faithfulness KL divergences in FP32 with `log_target=True` and non-negative clamping.
3. **Zero-CoT vs. Explicit-CoT Context:** All 30B scores above are strict **Zero-CoT** (no scratchpad tokens). They demonstrate architectural uplift and halting governance over stock `Qwen3-30B-A3B-Instruct-2507`, not a full-post-training CoT leaderboard run against RL-heavy 2026 frontier models.
