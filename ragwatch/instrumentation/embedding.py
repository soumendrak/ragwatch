"""Embedding-stage helpers.

When a function decorated with ``SpanKind.EMBEDDING`` returns a list of
floats, the result is automatically stored in the OTel context so that
the retrieval stage can compute ``chunk_relevance_score``.
"""

from __future__ import annotations

from typing import Any

from opentelemetry import trace as otel_trace

from ragwatch.core.context import set_query_embedding
from ragwatch.instrumentation.attributes import safe_set_attribute
from ragwatch.instrumentation.semconv import (
    EMBEDDING_DIMENSIONS,
    EMBEDDING_DURATION_MS,
    EMBEDDING_MODEL_NAME,
)


def set_embedding_attributes(
    span: otel_trace.Span,
    *,
    model_name: str | None = None,
    dimensions: int | None = None,
    duration_ms: float | None = None,
) -> None:
    """Set standard embedding span attributes.

    Args:
        span: Active span.
        model_name: Name of the embedding model.
        dimensions: Dimensionality of the embedding.
        duration_ms: Time taken to generate the embedding in milliseconds.
    """
    if model_name is not None:
        safe_set_attribute(span, EMBEDDING_MODEL_NAME, model_name)
    if dimensions is not None:
        safe_set_attribute(span, EMBEDDING_DIMENSIONS, dimensions)
    if duration_ms is not None:
        safe_set_attribute(span, EMBEDDING_DURATION_MS, duration_ms)


def store_embedding_in_context(result: Any) -> None:
    """If *result* looks like an embedding vector, store it in the query context.

    Args:
        result: Return value from the decorated function.
    """
    if isinstance(result, list) and result and isinstance(result[0], (int, float)):
        set_query_embedding(result[: max_embedding_dims()])


def max_embedding_dims() -> int:
    try:
        from ragwatch import get_active_config

        config = get_active_config()
        return config.max_embedding_dims if config is not None else 512
    except Exception:
        return 512
