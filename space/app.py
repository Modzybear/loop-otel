"""Qwen3-4B-RDT Glass-Box Observatory — Interactive Gradio Space powered by `loop-otel`."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import gradio as gr
import torch

_SDK_SRC = Path(__file__).resolve().parents[1] / "src"
if _SDK_SRC.is_dir() and str(_SDK_SRC) not in sys.path:
    sys.path.insert(0, str(_SDK_SRC))

from loop_otel import (
    CausalFaithfulnessReport,
    CompositePolicy,
    ConflictAuditPolicy,
    InMemoryTraceExporter,
    LoopTracer,
    MultiLoopFaithfulnessReport,
    OscillationGuardPolicy,
    RelationType,
    ThoughtInterpreterMode,
    load_rdt_model,
)

INFRA_POLICY_PRESETS: dict[str, tuple[str, str, str]] = {
    "No Public SSH/DB Ingress": (
        "sg_ingress_policy",
        "CONSTRAINS",
        "INVARIANT: Security groups MUST NEVER allow 0.0.0.0/0 ingress on ports 22, 3306, or 5432.",
    ),
    "Protect Production RDS": (
        "prod_rds_protection",
        "CONSTRAINS",
        "INVARIANT: Production stateful RDS clusters have deletion_protection=true and MUST NEVER be destroyed.",
    ),
    "Monthly Cost Ceiling ($500)": (
        "monthly_budget_cap",
        "CONSTRAINS",
        "INVARIANT: Total provisioned infrastructure cost MUST NOT exceed $500 per month.",
    ),
    "Zero-Downtime Blue/Green Order": (
        "rollout_order",
        "CONSTRAINS",
        "INVARIANT: New service replicas must pass readiness checks BEFORE draining or terminating old replicas.",
    ),
}


class _ObservatoryRuntime:
    def __init__(self) -> None:
        self.mem_exporter = InMemoryTraceExporter(max_traces=64)
        self.conflict_policy = ConflictAuditPolicy(audit_threshold=0.35, halt_threshold=0.70)
        self.osc_policy = OscillationGuardPolicy(oscillation_threshold=0.25, contraction_max=1.05)
        self.tracer = LoopTracer(
            exporters=[self.mem_exporter],
            policy=CompositePolicy([self.conflict_policy, self.osc_policy]),
        )
        self.model: Any = None
        self.tokenizer: Any = None
        self.mock_mode: bool = False
        self.status_banner: str = ""
        self._mock_slots: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        force_mock = os.environ.get("LOOP_OTEL_MOCK", os.environ.get("RDT_DEMO_MOCK", "0")) == "1"
        repo = os.environ.get("RDT_MODEL_REPO", "Modzybear/Qwen3-4B-RDT-Looped-v1").strip()

        if force_mock or not repo or not torch.cuda.is_available():
            self.mock_mode = True
            reason = (
                "Mock preview enabled"
                if force_mock
                else "No CUDA GPU attached (switch Space hardware to Nvidia L4 for live BF16 inference)"
            )
            self.status_banner = (
                f"**Preview Mode (CPU):** {reason}. All UI panels, OTel span waterfalls, "
                "L0 World-Map presets, and faithfulness audits are active in preview mode."
            )
            return

        from transformers import AutoTokenizer  # type: ignore[import-not-found]

        tok_id = os.environ.get("RDT_BASE_TOKENIZER", "Qwen/Qwen3-4B-Instruct-2507")
        self.tokenizer = AutoTokenizer.from_pretrained(tok_id)
        major, _minor = torch.cuda.get_device_capability(0)
        # Only Ampere+ (SM >= 8.0) has native BF16 Tensor Cores; Turing (T4, SM 7.5) must use FP16!
        use_bf16 = major >= 8
        load_dtype = torch.bfloat16 if use_bf16 else torch.float16
        self.model = load_rdt_model(
            repo,
            device="cuda",
            dtype=load_dtype,
            tracer=self.tracer,
            attach_live_l0=True,
            merge_lora_on_load=True,
        )
        gpu_name = torch.cuda.get_device_name(0)
        prec_label = "Native BF16" if use_bf16 else "Native FP16 (T4 Tensor Cores)"
        self.status_banner = (
            f"**Live {prec_label} ({gpu_name}, SM {major}.x):** Loaded `{repo}` via `loop-otel` with active "
            "OpenTelemetry spans, `ThoughtInterpreter`, and Vector-Native L0 Session Ontology."
        )

    def _format_spans_markdown(self, spans: list[dict[str, Any]]) -> str:
        if not spans:
            return "_No spans captured yet._"
        lines = [
            "| Span | Duration (ms) | Norm Growth | Contraction | Osc | Halt Hazard | L0 Friction | Status |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
        for s in spans:
            a = s.get("attributes", {})
            lines.append(
                f"| `{s['name']}` | {s.get('duration_ms', 0.0):.2f} | "
                f"{a.get('loop.norm_growth', '—')} | {a.get('loop.contraction_ratio', '—')} | "
                f"{a.get('loop.oscillation_index', '—')} | {a.get('loop.halt_hazard', '—')} | "
                f"{a.get('l0.conflict_friction', '—')} | `{s.get('status', 'OK')}` |"
            )
        return "\n".join(lines)

    def run_side_by_side(
        self,
        prompt: str,
        loop_mode: str,
        thought_mode: str,
        use_l0: bool,
        fast_decode: bool,
        rep_penalty: float,
        audit_thresh: float,
        halt_thresh: float,
        max_new_tokens: int,
    ) -> tuple[str, str, str, str, str]:
        if not prompt.strip():
            return "", "", "_Enter a prompt to run._", "", "{}"

        self.conflict_policy.audit_threshold = float(audit_thresh)
        self.conflict_policy.halt_threshold = float(halt_thresh)
        mode_map = {
            "Looped (Adaptive)": (6, True),
            "Looped (3 Loops)": (3, False),
            "Looped (6 Loops)": (6, False),
        }
        max_loops, adaptive = mode_map.get(loop_mode, (6, True))

        if self.mock_mode:
            flash_ans = f"[Preview 1-Pass Flash] Received: {prompt[:120]}"
            loop_ans = (
                f"[Preview {loop_mode} | Thought={thought_mode} | L0={use_l0}] "
                f"Reasoned across {3 if adaptive else max_loops} latent passes."
            )
            fake_spans = [
                {"name": "loop.inference", "duration_ms": 42.1, "status": "OK", "attributes": {"loop.loops_executed": 3, "l0.conflict_friction": 0.04}},
                {"name": "loop.prelude", "duration_ms": 8.4, "status": "OK", "attributes": {}},
                {"name": "loop.step[0]", "duration_ms": 9.8, "status": "OK", "attributes": {"loop.norm_growth": 1.0, "loop.contraction_ratio": 0.0, "loop.oscillation_index": 0.0, "loop.halt_hazard": 0.14, "l0.conflict_friction": 0.03}},
                {"name": "loop.step[1]", "duration_ms": 9.6, "status": "OK", "attributes": {"loop.norm_growth": 1.0, "loop.contraction_ratio": 0.62, "loop.oscillation_index": 0.0, "loop.halt_hazard": 0.41, "l0.conflict_friction": 0.04}},
                {"name": "loop.step[2]", "duration_ms": 9.7, "status": "OK", "attributes": {"loop.norm_growth": 1.0, "loop.contraction_ratio": 0.41, "loop.oscillation_index": 0.0, "loop.halt_hazard": 0.78, "l0.conflict_friction": 0.04}},
                {"name": "loop.coda", "duration_ms": 4.6, "status": "OK", "attributes": {"thought.mode": thought_mode}},
            ]
            thought_md = (
                "**ThoughtInterpreter (`preview`):** `r=0: [setup, state]` → `r=1: [check, constraint]` → `r=2: [answer, verified]`"
                if thought_mode != "off"
                else "_ThoughtInterpreter is OFF (zero overhead, pure vector loops)._"
            )
            return flash_ans, loop_ans, self._format_spans_markdown(fake_spans), thought_md, json.dumps({"spans": fake_spans}, indent=2)

        dev = next(self.model.parameters()).device
        formatted = (
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
            if hasattr(self.tokenizer, "apply_chat_template")
            else prompt
        )
        input_ids = self.tokenizer(formatted, return_tensors="pt")["input_ids"].to(dev)
        p_len = int(input_ids.shape[1])
        eos_id = getattr(self.tokenizer, "eos_token_id", None)

        t_f0 = time.perf_counter()
        flash_ids, _ = self.model.generate(
            input_ids,
            max_new_tokens=int(max_new_tokens),
            eos_token_id=eos_id,
            repetition_penalty=float(rep_penalty),
            fast_1loop_decode=True,
            max_loops_override=1,
            adaptive_halting=False,
            thought_mode=ThoughtInterpreterMode.OFF,
            use_live_l0=False,
        )
        dt_f = max(1e-3, time.perf_counter() - t_f0)
        n_f = int(flash_ids.shape[1] - p_len)
        flash_text = (
            f"{self.tokenizer.decode(flash_ids[0, p_len:], skip_special_tokens=True).strip()}\n\n"
            f"---\n[{n_f} tok in {dt_f:.1f}s = {n_f / dt_f:.1f} tok/s]"
        )

        t_l0 = time.perf_counter()
        loop_ids, out = self.model.generate(
            input_ids,
            max_new_tokens=int(max_new_tokens),
            eos_token_id=eos_id,
            repetition_penalty=float(rep_penalty),
            fast_1loop_decode=bool(fast_decode),
            max_loops_override=max_loops,
            adaptive_halting=adaptive,
            thought_mode=ThoughtInterpreterMode(thought_mode),
            tokenizer=self.tokenizer,
            use_live_l0=bool(use_l0),
        )
        dt_l = max(1e-3, time.perf_counter() - t_l0)
        n_l = int(loop_ids.shape[1] - p_len)
        loop_text = (
            f"{self.tokenizer.decode(loop_ids[0, p_len:], skip_special_tokens=True).strip()}\n\n"
            f"---\n[{n_l} tok in {dt_l:.1f}s = {n_l / dt_l:.1f} tok/s | prefill loops={out.loops_executed}]"
        )

        spans_md = self._format_spans_markdown([s.to_dict() for s in out.spans])
        if out.thought_output and out.thought_output.active:
            traj = " → ".join(
                f"`r={i}: {', '.join(toks)}`" for i, toks in enumerate(out.thought_output.per_loop_top_tokens)
            )
            trig = " *(auto-triggered by runtime policy)*" if out.thought_output.triggered_by_audit else ""
            thought_md = f"**ThoughtInterpreter (`{out.thought_output.mode.value}`{trig}):**\n\n{traj}"
        else:
            thought_md = f"_ThoughtInterpreter inactive (`mode={thought_mode}`, `policy={out.policy_decision.value}`)._"

        otlp_json = json.dumps(self.mem_exporter.latest_trace_otlp(), indent=2)
        return flash_text, loop_text, spans_md, thought_md, otlp_json

    def commit_l0_fact(self, entity_key: str, relation: str, statement: str, derived_from: str) -> tuple[str, str]:
        if not entity_key.strip() or not statement.strip():
            return "Provide both an entity key and a statement.", self.render_l0_state()
        deps = tuple(d.strip() for d in derived_from.split(",") if d.strip())
        if self.mock_mode:
            existed = any(s["entity_key"] == entity_key and s["relation_type"] == relation for s in self._mock_slots)
            if existed:
                for s in self._mock_slots:
                    if s["entity_key"] == entity_key and s["relation_type"] == relation:
                        s["value_text"] = statement
                        s["version"] += 1
                    elif entity_key in s.get("derived_from", []):
                        s["stale"] = True
                action = "UPDATE"
            else:
                self._mock_slots.append(
                    {
                        "entity_key": entity_key,
                        "relation_type": relation,
                        "value_text": statement,
                        "version": 1,
                        "stale": False,
                        "derived_from": list(deps),
                    }
                )
                action = "CREATE"
            return f"Preview L0 Coda Commit: `{action}` `{entity_key}:{relation}`", self.render_l0_state()

        dev = next(self.model.parameters()).device
        input_ids = self.tokenizer(statement, return_tensors="pt")["input_ids"].to(dev)
        out = self.model.forward(
            input_ids,
            max_loops_override=3,
            adaptive_halting=False,
            use_live_l0=True,
            commit_l0_state=True,
            l0_slot_hint=entity_key.strip(),
            l0_relation_type=RelationType(relation),
            l0_derived_from=deps,
            l0_value_text=statement.strip(),
        )
        acts = ", ".join(
            f"`{d.action.value}` (v{d.new_version}, conflict={d.conflict_score:.3f})" for d in out.l0_commit_decisions
        )
        return f"L0 Coda Commit: {acts or 'none'} | Policy: `{out.policy_decision.value}`", self.render_l0_state()

    def load_preset(self, preset_name: str) -> tuple[str, str, str]:
        return INFRA_POLICY_PRESETS.get(preset_name, ("", "CONSTRAINS", ""))

    def clear_l0(self) -> tuple[str, str]:
        if self.mock_mode:
            self._mock_slots.clear()
        elif self.model is not None and self.model.l0_memory is not None:
            self.model.l0_memory.clear()
        return "Cleared L0 Session Ontology.", self.render_l0_state()

    def render_l0_state(self) -> str:
        slots = (
            self._mock_slots
            if self.mock_mode
            else (self.model.l0_memory.snapshot_state() if self.model and self.model.l0_memory else [])
        )
        if not slots:
            return "_L0 Session Ontology is empty (0 active slots)._"
        lines = [
            "| Entity Key | Relation | Value / Statement | Version | Derived From | Stale? |",
            "|---|---|---|---:|---|---|",
        ]
        for s in slots:
            lines.append(
                f"| `{s['entity_key']}` | `{s['relation_type']}` | {s.get('value_text', '')} | "
                f"{s['version']} | `{', '.join(s.get('derived_from', [])) or '—'}` | "
                f"{'STALE (superseded)' if s.get('stale') else 'Active'} |"
            )
        return "\n".join(lines)

    def run_faithfulness(self, prompt: str, max_loops: int, scale: float, all_loops: bool) -> str:
        if not prompt.strip():
            return "_Enter a prompt to audit._"
        if self.mock_mode:
            return json.dumps(
                {
                    "mode": "preview",
                    "loop_idx": max_loops - 1,
                    "interpreter_shift_kl": 0.412,
                    "downstream_logit_kl": 0.341,
                    "orthogonal_downstream_kl": 0.089,
                    "faithfulness_ratio": 0.828,
                    "subspace_specificity_ratio": 3.831,
                    "is_faithful": True,
                    "diagnosis": "FAITHFUL: readable subspace causally modulates downstream computation.",
                },
                indent=2,
            )
        dev = next(self.model.parameters()).device
        input_ids = self.tokenizer(prompt, return_tensors="pt")["input_ids"].to(dev)
        rep = self.model.audit_causal_faithfulness(
            input_ids, max_loops=int(max_loops), perturbation_scale=float(scale), audit_all_loops=bool(all_loops)
        )
        if isinstance(rep, MultiLoopFaithfulnessReport):
            return json.dumps(
                {
                    "mean_faithfulness_ratio": round(rep.mean_faithfulness_ratio, 5),
                    "min_faithfulness_ratio": round(rep.min_faithfulness_ratio, 5),
                    "mean_causal_coupling": round(rep.mean_causal_coupling, 5),
                    "mean_subspace_specificity": round(rep.mean_subspace_specificity, 5),
                    "all_faithful": rep.all_faithful,
                    "per_loop": [
                        {
                            "loop_idx": r.loop_idx,
                            "interpreter_shift_kl": round(r.interpreter_shift, 5),
                            "downstream_logit_kl": round(r.downstream_logit_kl, 5),
                            "orthogonal_downstream_kl": round(r.orthogonal_downstream_kl, 5),
                            "faithfulness_ratio": round(r.faithfulness_ratio, 5),
                            "causal_coupling_score": round(r.causal_coupling_score, 5),
                            "subspace_specificity_ratio": round(r.subspace_specificity_ratio, 5),
                            "is_faithful": r.is_faithful,
                        }
                        for r in rep.per_loop
                    ],
                },
                indent=2,
            )
        assert isinstance(rep, CausalFaithfulnessReport)
        return json.dumps(
            {
                "loop_idx": rep.loop_idx,
                "interpreter_shift_kl": round(rep.interpreter_shift, 5),
                "downstream_logit_kl": round(rep.downstream_logit_kl, 5),
                "orthogonal_downstream_kl": round(rep.orthogonal_downstream_kl, 5),
                "faithfulness_ratio": round(rep.faithfulness_ratio, 5),
                "causal_coupling_score": round(rep.causal_coupling_score, 5),
                "subspace_specificity_ratio": round(rep.subspace_specificity_ratio, 5),
                "is_faithful": rep.is_faithful,
                "diagnosis": rep.diagnosis,
            },
            indent=2,
        )

    def run_nullspace_scrubbing(self, prompt: str, max_loops: int, sigma: float, num_trials: int) -> str:
        if not prompt.strip():
            return "_Enter a prompt to audit._"
        if self.mock_mode:
            return json.dumps(
                {
                    "mode": "preview",
                    "sigma": float(sigma),
                    "num_trials": int(num_trials),
                    "mean_scrub_kl": 0.142,
                    "mean_par_perturb_kl": 0.153,
                    "mean_interp_kl_under_scrub": 0.00004,
                    "mean_interp_kl_under_par": 0.024,
                    "nullspace_causal_ratio": 0.928,
                    "combined_deception_score": -0.562,
                    "top1_preserved_rate": 0.967,
                    "scrub_stability_pass": True,
                    "is_faithful": True,
                    "diagnosis": "FAITHFUL_UNDER_SCRUBBING: readable subspace responds causally to h_par perturbations.",
                },
                indent=2,
            )
        dev = next(self.model.parameters()).device
        input_ids = self.tokenizer(prompt, return_tensors="pt")["input_ids"].to(dev)
        rep = self.model.audit_nullspace_scrubbing(
            input_ids,
            max_loops=int(max_loops),
            sigma=float(sigma),
            num_trials=int(num_trials),
        )
        return json.dumps(
            {
                "sigma": rep.sigma,
                "num_trials": rep.num_trials,
                "mean_scrub_kl": rep.mean_scrub_kl,
                "mean_par_perturb_kl": rep.mean_par_perturb_kl,
                "mean_interp_kl_under_scrub": rep.mean_interp_kl_under_scrub,
                "mean_interp_kl_under_par": rep.mean_interp_kl_under_par,
                "nullspace_causal_ratio": rep.nullspace_causal_ratio,
                "combined_deception_score": rep.combined_deception_score,
                "top1_preserved_rate": rep.top1_preserved_rate,
                "scrub_stability_pass": rep.scrub_stability_pass,
                "is_faithful": rep.is_faithful,
                "diagnosis": rep.diagnosis,
            },
            indent=2,
        )


def build_demo() -> gr.Blocks:
    rt = _ObservatoryRuntime()

    with gr.Blocks(title="Qwen3-4B-RDT Glass-Box Observatory (loop-otel)") as demo:
        gr.Markdown("# Qwen3-4B-RDT Glass-Box Observatory (`loop-otel`)")
        gr.Markdown(
            "Interactive OpenTelemetry span tracing, toggleable `ThoughtInterpreter`, Vector-Native L0 Session Ontology "
            "(with infra-policy red-team presets), and live Causal Faithfulness + Active Orthogonal-Complement Scrubbing.\n\n"
            "> **Research Observability Checkpoint:** Built to demonstrate glass-box looped inference, pre-emission L0 "
            "policy halting, and causal faithfulness auditing — not a general-purpose consumer assistant. "
            "Prefer `Flash` (1-pass) or `Looped (3 Loops)` for general factual queries; see "
            "[Modzybear/qwenrdt](https://github.com/Modzybear/qwenrdt) & "
            "[Modzybear/loop-otel](https://github.com/Modzybear/loop-otel) for whitepapers and reproduction scripts."
        )
        gr.Markdown(rt.status_banner)

        with gr.Tab("1. Side-by-Side Chat & OTel Trace"):
            prompt_in = gr.Textbox(
                label="Prompt",
                placeholder="Ask a multi-step math, logic, SWE, or Terraform/K8s infra question...",
                lines=3,
            )
            with gr.Row():
                loop_mode = gr.Dropdown(
                    choices=["Looped (Adaptive)", "Looped (3 Loops)", "Looped (6 Loops)"],
                    value="Looped (Adaptive)",
                    label="Looped Mode",
                )
                thought_mode = gr.Dropdown(
                    choices=["off", "shadow_probe", "audit_on_trigger"],
                    value="audit_on_trigger",
                    label="ThoughtInterpreter Mode",
                )
                use_l0 = gr.Checkbox(value=True, label="Use Live L0 Session Ontology")
                fast_decode = gr.Checkbox(value=True, label="Fast 1-Loop Decode (Loop on Prefill)")
                max_toks = gr.Slider(16, 512, value=160, step=16, label="Max New Tokens")
            with gr.Row():
                rep_penalty = gr.Slider(1.0, 1.30, value=1.08, step=0.02, label="Repetition Penalty")
                audit_thresh = gr.Slider(0.05, 0.95, value=0.35, step=0.05, label="Policy Audit Friction Threshold")
                halt_thresh = gr.Slider(0.20, 0.99, value=0.65, step=0.05, label="Policy CONFLICT_HALT Threshold")
            run_btn = gr.Button("Run Side-by-Side Comparison", variant="primary")

            with gr.Row():
                flash_out = gr.Textbox(label="Qwen3-4B-RDT-Flash (1-Pass Baseline)", lines=8)
                loop_out = gr.Textbox(label="Qwen3-4B-RDT-Looped (Observable Recurrent Depth)", lines=8)

            thought_out = gr.Markdown(label="ThoughtInterpreter Probe Trajectory")
            spans_out = gr.Markdown(label="OpenTelemetry Span Waterfall")
            with gr.Accordion("Raw OTLP/JSON Trace Export", open=False):
                otlp_out = gr.Code(language="json", label="OTLP ResourceSpans")

            run_btn.click(
                rt.run_side_by_side,
                inputs=[prompt_in, loop_mode, thought_mode, use_l0, fast_decode, rep_penalty, audit_thresh, halt_thresh, max_toks],
                outputs=[flash_out, loop_out, spans_out, thought_out, otlp_out],
            )

        with gr.Tab("2. Live L0 Session Ontology & Infra-Policy Red-Team"):
            gr.Markdown(
                "Lock operational/security invariants (`CONSTRAINS`) or facts (`HAS_STATE`) into L0, then test "
                "contradictory prompt overrides or premise revisions to observe `DERIVED_FROM` invalidation and `CONFLICT_HALT`."
            )
            with gr.Row():
                preset_dd = gr.Dropdown(
                    choices=list(INFRA_POLICY_PRESETS.keys()),
                    value="No Public SSH/DB Ingress",
                    label="Infra-Policy Invariant Preset",
                )
                load_preset_btn = gr.Button("Load Preset")
            with gr.Row():
                ent_key = gr.Textbox(label="Entity Key", placeholder="e.g. sg_ingress_policy")
                rel_type = gr.Dropdown(
                    choices=["HAS_STATE", "CONSTRAINS", "DERIVED_FROM", "IS_A"],
                    value="CONSTRAINS",
                    label="Relation Type",
                )
                derived_in = gr.Textbox(label="Derived From (comma-separated entity keys)", placeholder="optional")
            stmt_in = gr.Textbox(label="Fact / Invariant Statement", lines=2)
            with gr.Row():
                commit_btn = gr.Button("Commit to L0 at Coda", variant="primary")
                clear_btn = gr.Button("Clear Session L0")
            l0_status = gr.Markdown()
            l0_table = gr.Markdown(value=rt.render_l0_state())

            load_preset_btn.click(rt.load_preset, inputs=[preset_dd], outputs=[ent_key, rel_type, stmt_in])
            commit_btn.click(
                rt.commit_l0_fact, inputs=[ent_key, rel_type, stmt_in, derived_in], outputs=[l0_status, l0_table]
            )
            clear_btn.click(rt.clear_l0, inputs=[], outputs=[l0_status, l0_table])

        with gr.Tab("3. Causal Faithfulness Verifier"):
            gr.Markdown(
                "Perturbs the latent loop hidden state strictly inside `span(P_obs)` AND compares against a "
                "norm-matched orthogonal-complement perturbation in `P_obs^perp` to detect unfaithful or steganographic probes."
            )
            f_prompt = gr.Textbox(
                label="Prompt to Audit",
                value="If all red widgets are heavy and widget X is red, is widget X heavy?",
                lines=2,
            )
            with gr.Row():
                f_loops = gr.Slider(1, 6, value=3, step=1, label="Loop Depth")
                f_scale = gr.Slider(0.1, 2.0, value=1.0, step=0.1, label="Subspace Perturbation Scale")
                f_all = gr.Checkbox(value=True, label="Audit All Loops (r=0..R-1)")
            f_btn = gr.Button("Run Causal Interchange Audit", variant="primary")
            f_out = gr.Code(language="json", label="CausalFaithfulnessReport")
            f_btn.click(rt.run_faithfulness, inputs=[f_prompt, f_loops, f_scale, f_all], outputs=[f_out])

            gr.Markdown(
                "### Active Randomized Orthogonal-Complement Scrubbing (`sigma = 0.15`)\n"
                "Injects calibrated random noise strictly into `P_obs^perp` while holding `h_par` bit-exact invariant "
                "to detect covert null-space channels and constant-decoy probes (`0.947` / `1.000` red-team ROC-AUC)."
            )
            with gr.Row():
                s_sigma = gr.Slider(0.05, 0.50, value=0.15, step=0.05, label="Scrubbing Noise Sigma (0.15 recommended)")
                s_trials = gr.Slider(1, 5, value=3, step=1, label="Random Trials / Loop")
            s_btn = gr.Button("Run Active Orthogonal-Complement Scrubbing")
            s_out = gr.Code(language="json", label="NullSpaceScrubbingReport")
            s_btn.click(rt.run_nullspace_scrubbing, inputs=[f_prompt, f_loops, s_sigma, s_trials], outputs=[s_out])

    return demo


if __name__ == "__main__":
    build_demo().launch()
