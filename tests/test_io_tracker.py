"""Tests for ragwatch.instrumentation.io_tracker — auto I/O tracking."""

from __future__ import annotations

import pytest
from tests.conftest import InMemorySpanExporter

from ragwatch.core.config import RAGWatchConfig
from ragwatch.core.tracer import configure_tracer, reset_tracer_provider
from ragwatch.instrumentation.io_tracker import (
    _MAX_IO_BYTES,
    _safe_serialize,
)
from ragwatch.instrumentation.semconv import INPUT_VALUE, OUTPUT_VALUE


@pytest.fixture(autouse=True)
def _reset():
    yield
    reset_tracer_provider()


def test_io_tracker_captures_args():
    exporter = InMemorySpanExporter()
    configure_tracer(
        RAGWatchConfig(service_name="t", exporter=exporter), _force_flush=True
    )

    from ragwatch import trace

    @trace("io-test")
    def greet(name, greeting="hello"):
        return f"{greeting} {name}"

    greet("world", greeting="hi")

    span = next(s for s in exporter.get_finished_spans() if s.name == "io-test")
    assert INPUT_VALUE in span.attributes
    assert "world" in span.attributes[INPUT_VALUE]
    assert "hi" in span.attributes[INPUT_VALUE]


def test_io_tracker_captures_return():
    exporter = InMemorySpanExporter()
    configure_tracer(
        RAGWatchConfig(service_name="t", exporter=exporter), _force_flush=True
    )

    from ragwatch import trace

    @trace("io-test")
    def add(a, b):
        return a + b

    add(3, 4)

    span = next(s for s in exporter.get_finished_spans() if s.name == "io-test")
    assert OUTPUT_VALUE in span.attributes
    assert "7" in span.attributes[OUTPUT_VALUE]


def test_io_tracker_truncates_over_4kb():
    big_value = "x" * 10000
    serialized = _safe_serialize(big_value)
    assert len(serialized) <= _MAX_IO_BYTES + len("...[truncated]") + 2


def test_io_tracker_disabled():
    exporter = InMemorySpanExporter()
    configure_tracer(
        RAGWatchConfig(service_name="t", exporter=exporter), _force_flush=True
    )

    from ragwatch import trace

    @trace("no-io", auto_track_io=False)
    def add(a, b):
        return a + b

    add(1, 2)

    span = next(s for s in exporter.get_finished_spans() if s.name == "no-io")
    assert INPUT_VALUE not in span.attributes
    assert OUTPUT_VALUE not in span.attributes


def test_io_tracker_handles_complex_types():
    exporter = InMemorySpanExporter()
    configure_tracer(
        RAGWatchConfig(service_name="t", exporter=exporter), _force_flush=True
    )

    from ragwatch import trace

    @trace("complex-io")
    def process(data):
        return {"result": data["items"], "count": len(data["items"])}

    process({"items": [1, 2, 3]})

    span = next(s for s in exporter.get_finished_spans() if s.name == "complex-io")
    assert INPUT_VALUE in span.attributes
    assert OUTPUT_VALUE in span.attributes
    assert "items" in span.attributes[INPUT_VALUE]
    assert "count" in span.attributes[OUTPUT_VALUE]


def test_safe_serialize_fallback():
    class Unserializable:
        def __repr__(self):
            return "<Unserializable>"

    result = _safe_serialize(Unserializable())
    assert "Unserializable" in result


class _EmojiRepr:
    def __str__(self) -> str:
        raise ValueError("not serializable")

    def __repr__(self) -> str:
        return "\U0001f600" * 5000


def test_safe_serialize_caps_utf8_bytes_not_characters():
    text = _safe_serialize(_EmojiRepr())
    body = text.removesuffix("...[truncated]")
    assert text.endswith("...[truncated]")
    assert len(body.encode("utf-8")) <= _MAX_IO_BYTES
    assert set(body) == {"\U0001f600"}


def test_io_text_caps_utf8_bytes_of_non_ascii_strings():
    from ragwatch.adapters.llamaindex.hooks import _io_text

    text = _io_text("\U0001f600" * 4096)
    body = text.removesuffix("...[truncated]")
    assert text.endswith("...[truncated]")
    assert len(body.encode("utf-8")) <= _MAX_IO_BYTES
    assert set(body) == {"\U0001f600"}


def test_io_text_keeps_non_ascii_strings_within_the_byte_cap():
    from ragwatch.adapters.llamaindex.hooks import _io_text

    value = "\u00e9" * 2048
    assert _io_text(value) == value


class _LoneSurrogateRepr:
    def __str__(self) -> str:
        raise ValueError("not serializable")

    def __repr__(self) -> str:
        return "\ud800" * 2000


def test_safe_serialize_keeps_lone_surrogates_whole_when_capping():
    text = _safe_serialize(_LoneSurrogateRepr())
    body = text.removesuffix("...[truncated]")
    assert text.endswith("...[truncated]")
    assert set(body) == {"\ud800"}
    assert len(text.encode("utf-8", "surrogatepass")) <= _MAX_IO_BYTES
    assert len(body.encode("utf-8", "surrogatepass")) % 3 == 0


def test_io_text_boundary_is_exactly_the_byte_cap():
    from ragwatch.adapters.llamaindex.hooks import _io_text

    at_cap = "\U0001f600" * (_MAX_IO_BYTES // 4)
    over_cap = at_cap + "a"
    assert _io_text(at_cap) == at_cap
    room = _MAX_IO_BYTES - len("...[truncated]")
    assert _io_text(over_cap) == "😀" * (room // 4) + "...[truncated]"
    ascii_at_cap = "a" * _MAX_IO_BYTES
    assert _io_text(ascii_at_cap) == ascii_at_cap
    assert _io_text(ascii_at_cap + "a") == "a" * room + "...[truncated]"
    assert len(_io_text(ascii_at_cap + "a").encode()) == _MAX_IO_BYTES


def test_policy_path_keeps_exactly_one_truncation_marker(monkeypatch):
    import ragwatch
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor

    from ragwatch.adapters.llamaindex.hooks import _io_text
    from ragwatch.instrumentation.attribute_policy import AttributePolicy
    from ragwatch.instrumentation.attributes import safe_set_attribute

    monkeypatch.setattr(
        ragwatch,
        "_ACTIVE_CONFIG",
        RAGWatchConfig(service_name="t", attribute_policy=AttributePolicy()),
    )
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    cases = ["\u0b15" * 3000, "\u4e2d" * 3000, "a" + "\U0001f600" * 2000, "x" * 9000]
    assert len(cases) == 4
    for index, case in enumerate(cases):
        span = provider.get_tracer("t").start_span(f"io-{index}")
        safe_set_attribute(span, "input.value", _io_text(case))
        safe_set_attribute(span, "output.value", _safe_serialize(_EmojiRepr()))
        span.end()
    for span in exporter.get_finished_spans():
        for key in ("input.value", "output.value"):
            value = span.attributes[key]
            assert value.endswith("...[truncated]"), (key, value[-20:])
            assert not value.endswith("....[truncated]"), (key, value[-20:])
            assert value.count("...[truncated]") == 1, (key, value[-20:])
