"""Auto I/O tracking for decorated functions.

Captures function arguments as ``input.value`` and return value as
``output.value`` on the active span.  Values are JSON-serialized and
truncated at 4 KB.
"""

from __future__ import annotations

import json
from typing import Any

from opentelemetry import trace as otel_trace

from ragwatch.instrumentation.attributes import safe_set_attribute
from ragwatch.instrumentation.semconv import INPUT_VALUE, OUTPUT_VALUE

_MAX_IO_BYTES = 4096


def _safe_serialize(value: Any) -> str:
    """JSON-serialize *value*, falling back to ``repr`` on failure."""
    try:
        text = json.dumps(value, default=str)
    except (TypeError, ValueError, OverflowError):
        text = repr(value)
    return _cap_utf8_bytes(text)


def _cap_utf8_bytes(text: str) -> str:
    encoded = text.encode("utf-8", "surrogatepass")
    if len(encoded) <= _MAX_IO_BYTES:
        return text
    kept = encoded[:_MAX_IO_BYTES]
    while True:
        try:
            return kept.decode("utf-8", "surrogatepass") + "...[truncated]"
        except UnicodeDecodeError:
            kept = kept[:-1]


def _get_io_policy():
    """Return the active AttributePolicy if it has I/O redaction keys."""
    try:
        from ragwatch import get_active_config

        cfg = get_active_config()
        if cfg is not None and cfg.attribute_policy is not None:
            return cfg.attribute_policy
    except Exception:
        pass
    return None


def track_input(span: otel_trace.Span, args: tuple, kwargs: dict) -> None:
    """Record function arguments on *span* as ``input.value``.

    Args:
        span: The active OTel span.
        args: Positional arguments passed to the function.
        kwargs: Keyword arguments passed to the function.
    """
    payload: dict[str, Any] = {}
    if args:
        payload["args"] = list(args)
    if kwargs:
        payload["kwargs"] = kwargs
    policy = _get_io_policy()
    if policy is not None:
        payload = policy.scrub_io_payload(payload)
    safe_set_attribute(span, INPUT_VALUE, _safe_serialize(payload))


def track_output(span: otel_trace.Span, result: Any) -> None:
    """Record the return value on *span* as ``output.value``.

    Args:
        span: The active OTel span.
        result: The return value of the decorated function.
    """
    policy = _get_io_policy()
    scrubbed = result
    if policy is not None:
        scrubbed = policy.scrub_io_payload(result)
    safe_set_attribute(span, OUTPUT_VALUE, _safe_serialize(scrubbed))
