"""OpenAI-Compatible FastAPI Server with Live OpenTelemetry Loop Trace & Faithfulness Endpoints."""

from __future__ import annotations

import time
import uuid
from typing import Any

import torch

from .modeling import (
    CausalFaithfulnessReport,
    MultiLoopFaithfulnessReport,
    ObservableRDTModel,
    RelationType,
    ThoughtInterpreterMode,
)
from .telemetry import InMemoryTraceExporter

MODEL_PRESETS: dict[str, tuple[int, bool]] = {
    "qwen3-4b-rdt-flash": (1, False),
    "qwen3-4b-rdt-looped-3": (3, False),
    "qwen3-4b-rdt-looped-6": (6, False),
    "qwen3-4b-rdt-looped-adaptive": (6, True),
}


def create_app(
    model: ObservableRDTModel,
    tokenizer: Any,
    *,
    memory_exporter: InMemoryTraceExporter | None = None,
) -> Any:
    """Build a FastAPI application serving `ObservableRDTModel` via OpenAI + OTel endpoints."""
    from fastapi import FastAPI, Response  # type: ignore[import-not-found]
    from pydantic import BaseModel, Field  # type: ignore[import-not-found]

    mem_exp = memory_exporter
    if mem_exp is None:
        for exp in model.tracer.exporters:
            if isinstance(exp, InMemoryTraceExporter):
                mem_exp = exp
                break
        if mem_exp is None:
            mem_exp = InMemoryTraceExporter()
            model.tracer.exporters.append(mem_exp)

    app = FastAPI(title="loop-otel Glass-Box Inference Server", version="0.1.0")

    class ChatMessage(BaseModel):
        role: str
        content: str

    class ChatCompletionRequest(BaseModel):
        model: str = "qwen3-4b-rdt-looped-adaptive"
        messages: list[ChatMessage]
        max_tokens: int = Field(default=128, ge=1, le=2048)
        temperature: float = Field(default=0.0, ge=0.0, le=2.0)
        thought_mode: str = "off"
        use_live_l0: bool = True
        commit_l0: bool = False
        l0_slot_hint: str | None = None
        l0_relation_type: str = "HAS_STATE"

    class FaithfulnessRequest(BaseModel):
        prompt: str
        max_loops: int = Field(default=3, ge=1, le=6)
        perturbation_scale: float = Field(default=0.5, gt=0.0, le=5.0)
        audit_all_loops: bool = False

    def _encode_messages(messages: list[ChatMessage]) -> torch.LongTensor:
        if hasattr(tokenizer, "apply_chat_template"):
            text = tokenizer.apply_chat_template(
                [{"role": m.role, "content": m.content} for m in messages],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            text = "\n".join(f"{m.role}: {m.content}" for m in messages) + "\nassistant:"
        dev = next(model.parameters()).device
        return tokenizer(text, return_tensors="pt")["input_ids"].to(dev)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "models": list(MODEL_PRESETS.keys()),
            "l0_slots": model.l0_memory.num_slots if model.l0_memory is not None else 0,
        }

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        now = int(time.time())
        return {
            "object": "list",
            "data": [{"id": mid, "object": "model", "created": now, "owned_by": "loop-otel"} for mid in MODEL_PRESETS],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatCompletionRequest, response: Response) -> dict[str, Any]:
        max_loops, adaptive = MODEL_PRESETS.get(req.model, (6, True))
        t_mode = ThoughtInterpreterMode(
            req.thought_mode if req.thought_mode in ("off", "shadow_probe", "audit_on_trigger") else "off"
        )
        rel_type = (
            RelationType(req.l0_relation_type)
            if req.l0_relation_type in RelationType._value2member_map_
            else RelationType.HAS_STATE
        )

        input_ids = _encode_messages(req.messages)
        prompt_len = int(input_ids.shape[1])
        eos_id = getattr(tokenizer, "eos_token_id", None)
        gen_ids, prefill_out = model.generate(
            input_ids,
            max_new_tokens=req.max_tokens,
            eos_token_id=eos_id,
            temperature=req.temperature,
            max_loops_override=max_loops,
            adaptive_halting=adaptive,
            thought_mode=t_mode,
            tokenizer=tokenizer,
            use_live_l0=req.use_live_l0,
            commit_l0_on_prefill=req.commit_l0,
            l0_slot_hint=req.l0_slot_hint,
            l0_relation_type=rel_type,
        )
        new_tokens = gen_ids[0, prompt_len:]
        reply_text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

        response.headers["X-Loop-Trace-Id"] = prefill_out.trace_id
        response.headers["X-Loop-Executed"] = str(prefill_out.loops_executed)
        response.headers["X-Loop-Policy-Action"] = str(prefill_out.policy_decision.value)

        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": reply_text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_len,
                "completion_tokens": int(new_tokens.shape[0]),
                "total_tokens": prompt_len + int(new_tokens.shape[0]),
            },
            "loop_telemetry": {
                "trace_id": prefill_out.trace_id,
                "loops_executed": prefill_out.loops_executed,
                "policy_decision": prefill_out.policy_decision.value,
                "conflict_friction": round(prefill_out.last_conflict_friction, 5),
                "thought_probe_active": bool(prefill_out.thought_output and prefill_out.thought_output.active),
                "thought_probe_tokens": (
                    prefill_out.thought_output.per_loop_top_tokens
                    if (prefill_out.thought_output and prefill_out.thought_output.active)
                    else []
                ),
                "l0_commit_actions": [d.action.value for d in prefill_out.l0_commit_decisions],
                "spans": [s.to_dict() for s in prefill_out.spans],
            },
        }

    @app.get("/v1/traces/latest")
    def latest_trace(fmt: str = "compact") -> Any:
        return mem_exp.latest_trace_otlp() if fmt == "otlp" else {"spans": mem_exp.latest_trace()}

    @app.get("/v1/ontology/state")
    def ontology_state() -> dict[str, Any]:
        return {"slots": model.l0_memory.snapshot_state() if model.l0_memory is not None else []}

    @app.post("/v1/ontology/clear")
    def clear_ontology() -> dict[str, str]:
        if model.l0_memory is not None:
            model.l0_memory.clear()
        return {"status": "cleared"}

    @app.post("/v1/audit/faithfulness")
    def audit_faithfulness(req: FaithfulnessRequest) -> dict[str, Any]:
        dev = next(model.parameters()).device
        input_ids = tokenizer(req.prompt, return_tensors="pt")["input_ids"].to(dev)
        rep = model.audit_causal_faithfulness(
            input_ids,
            max_loops=req.max_loops,
            perturbation_scale=req.perturbation_scale,
            audit_all_loops=req.audit_all_loops,
        )
        if isinstance(rep, MultiLoopFaithfulnessReport):
            return {
                "mean_faithfulness_ratio": rep.mean_faithfulness_ratio,
                "min_faithfulness_ratio": rep.min_faithfulness_ratio,
                "mean_causal_coupling": rep.mean_causal_coupling,
                "mean_subspace_specificity": rep.mean_subspace_specificity,
                "all_faithful": rep.all_faithful,
                "per_loop": [
                    {
                        "loop_idx": r.loop_idx,
                        "interpreter_shift": r.interpreter_shift,
                        "downstream_logit_kl": r.downstream_logit_kl,
                        "faithfulness_ratio": r.faithfulness_ratio,
                        "causal_coupling_score": r.causal_coupling_score,
                        "orthogonal_downstream_kl": r.orthogonal_downstream_kl,
                        "subspace_specificity_ratio": r.subspace_specificity_ratio,
                        "is_faithful": r.is_faithful,
                    }
                    for r in rep.per_loop
                ],
            }
        assert isinstance(rep, CausalFaithfulnessReport)
        return {
            "loop_idx": rep.loop_idx,
            "interpreter_shift": rep.interpreter_shift,
            "downstream_logit_kl": rep.downstream_logit_kl,
            "faithfulness_ratio": rep.faithfulness_ratio,
            "causal_coupling_score": rep.causal_coupling_score,
            "orthogonal_downstream_kl": rep.orthogonal_downstream_kl,
            "subspace_specificity_ratio": rep.subspace_specificity_ratio,
            "is_faithful": rep.is_faithful,
            "diagnosis": rep.diagnosis,
        }

    return app
