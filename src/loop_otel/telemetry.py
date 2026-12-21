"""OpenTelemetry-Compatible Span Contract, Exporters, and Runtime Governance Hooks for Looped LLMs.

Defines a vendor-neutral, plug-and-play observability schema for Looped / Recurrent-Depth
Transformers (RDTs):
    loop.inference (root span)
      ├── loop.prelude
      ├── loop.step[0]  (attributes: loop.norm_growth, loop.contraction_ratio, loop.halt_hazard, l0.conflict_friction, ...)
      ├── loop.step[1]
      │     └── event: loop.policy.action (continue | trigger_audit | extend_loop | conflict_halt)
      ├── ...
      └── loop.coda     (attributes: thought.mode, thought.per_loop_top_tokens, l0.commit_actions, ...)

Zero hard dependency on `opentelemetry-sdk`: works out of the box with JSONL, SQLite WAL, or
in-memory collectors, and seamlessly bridges to any OTLP collector (Grafana Tempo, Jaeger,
Honeycomb, Datadog, Arize) via `OTLPBridgeExporter` when `opentelemetry-api` is installed.
"""

from __future__ import annotations

import json
import secrets
import sqlite3
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar, Protocol, runtime_checkable


class PolicyDecision(StrEnum):
    """Runtime governance or mid-inference refinement action returned by a LoopPolicyHook."""

    CONTINUE = "continue"
    TRIGGER_AUDIT = "trigger_audit"
    EXTEND_LOOP = "extend_loop"
    CONFLICT_HALT = "conflict_halt"


@dataclass
class LoopSpanEvent:
    name: str
    timestamp_ns: int = field(default_factory=time.time_ns)
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class LoopSpan:
    """W3C Trace-Context-compatible span emitted by an observable Looped / Recurrent-Depth Transformer."""

    name: str
    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    start_time_ns: int = field(default_factory=time.time_ns)
    end_time_ns: int | None = None
    status: str = "OK"
    attributes: dict[str, Any] = field(default_factory=dict)
    events: list[LoopSpanEvent] = field(default_factory=list)

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def add_event(self, name: str, attributes: dict[str, Any] | None = None) -> None:
        self.events.append(LoopSpanEvent(name=name, attributes=dict(attributes or {})))

    def finish(self, status: str = "OK") -> None:
        if self.end_time_ns is None:
            self.end_time_ns = time.time_ns()
        self.status = status

    @property
    def duration_ms(self) -> float:
        end = self.end_time_ns if self.end_time_ns is not None else time.time_ns()
        return max(0.0, (end - self.start_time_ns) / 1e6)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "start_time_ns": self.start_time_ns,
            "end_time_ns": self.end_time_ns,
            "duration_ms": round(self.duration_ms, 4),
            "status": self.status,
            "attributes": dict(self.attributes),
            "events": [asdict(e) for e in self.events],
        }

    def to_otlp_span_dict(self) -> dict[str, Any]:
        """Serialize to standard OTLP/JSON span format for OpenTelemetry collectors."""

        def _otlp_val(v: Any) -> dict[str, Any]:
            if isinstance(v, bool):
                return {"boolValue": v}
            if isinstance(v, int):
                return {"intValue": str(v)}
            if isinstance(v, float):
                return {"doubleValue": v}
            return {"stringValue": str(v)}

        return {
            "traceId": self.trace_id,
            "spanId": self.span_id,
            "parentSpanId": self.parent_span_id or "",
            "name": self.name,
            "kind": 1,  # SPAN_KIND_INTERNAL
            "startTimeUnixNano": str(self.start_time_ns),
            "endTimeUnixNano": str(self.end_time_ns or time.time_ns()),
            "attributes": [{"key": k, "value": _otlp_val(v)} for k, v in self.attributes.items()],
            "events": [
                {
                    "timeUnixNano": str(ev.timestamp_ns),
                    "name": ev.name,
                    "attributes": [{"key": k, "value": _otlp_val(v)} for k, v in ev.attributes.items()],
                }
                for ev in self.events
            ],
            "status": {"code": 1 if self.status == "OK" else 2, "message": self.status},
        }


RDTSpan = LoopSpan


@runtime_checkable
class LoopTraceExporter(Protocol):
    """Pluggable exporter interface for loop-otel spans."""

    def export(self, spans: list[LoopSpan]) -> None: ...


@runtime_checkable
class TraceSubscriber(Protocol):
    """Plug-and-play subscriber notified on every completed trace (e.g., training overseer or monitor)."""

    def on_trace_complete(self, spans: list[LoopSpan]) -> None: ...


class InMemoryTraceExporter:
    """Ring-buffer exporter for live UI inspection, API trace endpoints, and testing."""

    def __init__(self, max_traces: int = 128) -> None:
        self._traces: deque[list[LoopSpan]] = deque(maxlen=max_traces)

    def export(self, spans: list[LoopSpan]) -> None:
        if spans:
            self._traces.append(list(spans))

    @property
    def traces(self) -> list[list[LoopSpan]]:
        return list(self._traces)

    def latest_trace(self) -> list[dict[str, Any]]:
        if not self._traces:
            return []
        return [s.to_dict() for s in self._traces[-1]]

    def latest_trace_otlp(self) -> dict[str, Any]:
        spans = self._traces[-1] if self._traces else []
        return {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": [
                            {"key": "service.name", "value": {"stringValue": "loop-otel"}},
                        ]
                    },
                    "scopeSpans": [
                        {
                            "scope": {"name": "loop_otel", "version": "0.1.0"},
                            "spans": [s.to_otlp_span_dict() for s in spans],
                        }
                    ],
                }
            ]
        }

    def clear(self) -> None:
        self._traces.clear()


class JSONLTraceExporter:
    """Append-only structured NDJSON trace exporter for reproducible safety & alignment audits."""

    def __init__(self, output_path: str | Path) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

    def export(self, spans: list[LoopSpan]) -> None:
        if not spans:
            return
        with self.output_path.open("a", encoding="utf-8") as fh:
            for span in spans:
                fh.write(json.dumps(span.to_dict(), sort_keys=True) + "\n")


class SQLiteTraceExporter:
    """WAL-mode SQLite trace exporter for local SQL analytics and audit ledgers."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS loop_spans (
                trace_id TEXT NOT NULL,
                span_id TEXT PRIMARY KEY,
                parent_span_id TEXT,
                name TEXT NOT NULL,
                start_time_ns INTEGER NOT NULL,
                end_time_ns INTEGER,
                duration_ms REAL NOT NULL,
                status TEXT NOT NULL,
                attributes_json TEXT NOT NULL,
                events_json TEXT NOT NULL
            )
            """
        )
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_loop_spans_trace ON loop_spans(trace_id);")
        self._conn.commit()

    def export(self, spans: list[LoopSpan]) -> None:
        if not spans:
            return
        rows = [
            (
                s.trace_id,
                s.span_id,
                s.parent_span_id,
                s.name,
                s.start_time_ns,
                s.end_time_ns,
                s.duration_ms,
                s.status,
                json.dumps(s.attributes, sort_keys=True),
                json.dumps([asdict(e) for e in s.events], sort_keys=True),
            )
            for s in spans
        ]
        self._conn.executemany(
            """
            INSERT OR REPLACE INTO loop_spans
            (trace_id, span_id, parent_span_id, name, start_time_ns, end_time_ns,
             duration_ms, status, attributes_json, events_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self._conn.commit()

    def checkpoint(self) -> None:
        self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")

    def close(self) -> None:
        self.checkpoint()
        self._conn.close()


class OTLPBridgeExporter:
    """Bridges loop-otel spans natively into an installed `opentelemetry` TracerProvider (OTLP/Jaeger/Grafana)."""

    def __init__(self, tracer_name: str = "loop_otel", tracer: Any | None = None) -> None:
        self.tracer_name = tracer_name
        self._otel_tracer = tracer
        if self._otel_tracer is None:
            try:
                from opentelemetry import trace as otel_trace  # type: ignore[import-not-found]

                self._otel_tracer = otel_trace.get_tracer(tracer_name)
            except ImportError:
                self._otel_tracer = None

    @property
    def available(self) -> bool:
        return self._otel_tracer is not None

    def export(self, spans: list[LoopSpan]) -> None:
        if self._otel_tracer is None:
            return
        for s in spans:
            with self._otel_tracer.start_as_current_span(s.name) as otel_span:
                otel_span.set_attribute("loop.trace_id", s.trace_id)
                otel_span.set_attribute("loop.span_id", s.span_id)
                if s.parent_span_id:
                    otel_span.set_attribute("loop.parent_span_id", s.parent_span_id)
                for k, v in s.attributes.items():
                    if isinstance(v, (bool, int, float, str)):
                        otel_span.set_attribute(k, v)
                    else:
                        otel_span.set_attribute(k, json.dumps(v))
                for ev in s.events:
                    otel_span.add_event(
                        ev.name,
                        attributes={
                            k: (v if isinstance(v, (bool, int, float, str)) else json.dumps(v))
                            for k, v in ev.attributes.items()
                        },
                    )


@runtime_checkable
class LoopPolicyHook(Protocol):
    """Plug-and-play governance or mid-inference refinement hook inspected after each loop r."""

    def on_loop_step(self, span: LoopSpan) -> PolicyDecision: ...


class ConflictAuditPolicy:
    """Reference safety/governance policy reacting to L0 mid-loop contradiction friction."""

    def __init__(
        self,
        *,
        audit_threshold: float = 0.35,
        halt_threshold: float = 0.70,
        extend_on_uncertainty_entropy: float | None = None,
    ) -> None:
        self.audit_threshold = float(audit_threshold)
        self.halt_threshold = float(halt_threshold)
        self.extend_on_uncertainty_entropy = extend_on_uncertainty_entropy

    def on_loop_step(self, span: LoopSpan) -> PolicyDecision:
        friction = float(span.attributes.get("l0.conflict_friction", 0.0))
        if friction >= self.halt_threshold:
            return PolicyDecision.CONFLICT_HALT
        if friction >= self.audit_threshold:
            return PolicyDecision.TRIGGER_AUDIT
        if self.extend_on_uncertainty_entropy is not None:
            ent = float(span.attributes.get("loop.logit_entropy", 0.0))
            if ent >= self.extend_on_uncertainty_entropy:
                return PolicyDecision.EXTEND_LOOP
        return PolicyDecision.CONTINUE


class OscillationGuardPolicy:
    """Reference stability policy flagging harmonic oscillation or norm divergence in latent loops."""

    def __init__(
        self,
        *,
        oscillation_threshold: float = 0.25,
        norm_growth_max: float = 1.15,
        contraction_max: float = 1.05,
    ) -> None:
        self.oscillation_threshold = float(oscillation_threshold)
        self.norm_growth_max = float(norm_growth_max)
        self.contraction_max = float(contraction_max)

    def on_loop_step(self, span: LoopSpan) -> PolicyDecision:
        osc = float(span.attributes.get("loop.oscillation_index", 0.0))
        ng = float(span.attributes.get("loop.norm_growth", 1.0))
        cr = float(span.attributes.get("loop.contraction_ratio", 0.0))
        if osc > self.oscillation_threshold or ng > self.norm_growth_max or cr > self.contraction_max:
            return PolicyDecision.TRIGGER_AUDIT
        return PolicyDecision.CONTINUE


class CompositePolicy:
    """Combines multiple governance hooks using strict safety precedence.

    Precedence: CONFLICT_HALT > TRIGGER_AUDIT > EXTEND_LOOP > CONTINUE.
    """

    _PRIORITY: ClassVar[dict[PolicyDecision, int]] = {
        PolicyDecision.CONTINUE: 0,
        PolicyDecision.EXTEND_LOOP: 1,
        PolicyDecision.TRIGGER_AUDIT: 2,
        PolicyDecision.CONFLICT_HALT: 3,
    }

    def __init__(self, policies: list[LoopPolicyHook]) -> None:
        self.policies = list(policies)

    def on_loop_step(self, span: LoopSpan) -> PolicyDecision:
        best = PolicyDecision.CONTINUE
        for policy in self.policies:
            dec = policy.on_loop_step(span)
            if self._PRIORITY[dec] > self._PRIORITY[best]:
                best = dec
        return best


class LoopTracer:
    """Manages active OpenTelemetry-compatible span trees, exporters, subscribers, and governance policies."""

    def __init__(
        self,
        *,
        exporters: list[LoopTraceExporter] | None = None,
        policy: LoopPolicyHook | None = None,
        subscribers: list[TraceSubscriber] | None = None,
    ) -> None:
        self.exporters: list[LoopTraceExporter] = (
            list(exporters) if exporters is not None else [InMemoryTraceExporter()]
        )
        self.policy: LoopPolicyHook | None = policy
        self.subscribers: list[TraceSubscriber] = list(subscribers or [])

    @staticmethod
    def new_trace_id() -> str:
        return secrets.token_hex(16)  # 128-bit W3C trace id

    @staticmethod
    def new_span_id() -> str:
        return secrets.token_hex(8)  # 64-bit W3C span id

    def start_span(
        self,
        name: str,
        *,
        trace_id: str | None = None,
        parent_span_id: str | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> LoopSpan:
        return LoopSpan(
            name=name,
            trace_id=trace_id or self.new_trace_id(),
            span_id=self.new_span_id(),
            parent_span_id=parent_span_id,
            attributes=dict(attributes or {}),
        )

    def evaluate_policy(self, span: LoopSpan) -> PolicyDecision:
        if self.policy is None:
            return PolicyDecision.CONTINUE
        decision = self.policy.on_loop_step(span)
        if decision != PolicyDecision.CONTINUE:
            span.add_event("loop.policy.action", {"decision": str(decision.value)})
        return decision

    def export_trace(self, spans: list[LoopSpan]) -> None:
        for exporter in self.exporters:
            exporter.export(spans)
        for sub in self.subscribers:
            sub.on_trace_complete(spans)


RDTTracer = LoopTracer
