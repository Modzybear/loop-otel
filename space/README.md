---
title: Qwen3-4B-RDT Glass-Box Observatory
emoji: 🔭
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.23.1
app_file: app.py
suggested_hardware: l4x1
license: apache-2.0
pinned: false
---

# Qwen3-4B-RDT Glass-Box Observatory (`loop-otel`)

Interactive research observatory for **`Modzybear/Qwen3-4B-RDT-Looped-v1`** and **`Modzybear/Qwen3-4B-RDT-Flash-v1`**, demonstrating OpenTelemetry span tracing (`loop-otel`), mid-loop Vector-Native L0 policy halting (`CONFLICT_HALT`), and live Causal Faithfulness + Active Orthogonal-Complement Scrubbing.

- **Observability SDK & Whitepapers:** [Modzybear/loop-otel](https://github.com/Modzybear/loop-otel)
- **Qwen-RDT Hub & Clean Reproduction Recipes:** [Modzybear/qwenrdt](https://github.com/Modzybear/qwenrdt)

> **Note:** This Space hosts research observability checkpoints (not general-purpose consumer assistants). Prefer `Flash` (1-pass) or `Looped (3 Loops)` for general factual queries.

## Space Configuration
- Variable `RDT_MODEL_REPO`: `Modzybear/Qwen3-4B-RDT-Looped-v1`
- Recommended hardware: **Nvidia L4 (`1x24GB`)** or **Nvidia T4 (`16GB` FP16 Tensor Cores)** with **15-minute sleep-on-idle** (runs automatically in CPU preview mode when no GPU is attached).
