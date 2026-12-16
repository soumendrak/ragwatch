"""Tests for ragwatch.adapters.llamaindex.

LlamaIndex itself is an optional extra, so the callback handler is driven
with the same ``on_event_start`` / ``on_event_end`` calls (and payload
shapes) that LlamaIndex's ``CallbackManager`` makes.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from tests.conftest import InMemorySpanExporter

from ragwatch.adapters.base import FrameworkAdapter
from ragwatch.adapters.llamaindex import (
    LlamaIndexAdapter,
    RagWatchCallbackHandler,
    chat_engine,
    ingestion,
    query_engine,
    retriever,
)
from ragwatch.core.config import RAGWatchConfig
from ragwatch.core.context import get_query_embedding
from ragwatch.core.tracer import configure_tracer, reset_tracer_provider
from ragwatch.instrumentation.semconv import (
    CHUNK_RELEVANCE_SCORES,
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL_NAME,
    ERROR_TYPE,
    INPUT_VALUE,
    OPENINFERENCE_SPAN_KIND,
    OUTPUT_VALUE,
    RESPONSE_LENGTH,
    RETRIEVAL_CHUNKS_RETURNED,
    RETRIEVAL_TOP_K,
)


@pytest.fixture(autouse=True)
def _setup():
    exporter = InMemorySpanExporter()
    configure_tracer(
        RAGWatchConfig(service_name="t", exporter=exporter), _force_flush=True
    )
    yield exporter
    reset_tracer_provider()


def _node(text, score=None, embedding=None, **meta):
    inner = SimpleNamespace(
        get_content=lambda: text,
        metadata=meta,
        ref_doc_id="doc-1",
        embedding=embedding,
    )
    return SimpleNamespace(node=inner, score=score)


def _spans(exporter):
    return {s.name: s for s in exporter.get_finished_spans()}


# -- adapter ----------------------------------------------------------------


def test_adapter_is_framework_adapter():
    assert isinstance(LlamaIndexAdapter(), FrameworkAdapter)
    assert LlamaIndexAdapter().name == "llamaindex"


def test_adapter_extract_state():
    adapter = LlamaIndexAdapter()
    assert adapter.extract_state((), {"q": 1}) == {"q": 1}
    assert adapter.extract_state(("x", {"a": 1}), {}) == {"a": 1}
    assert adapter.extract_state(("x",), {}) is None


def test_adapter_normalize_response_object():
    tool = SimpleNamespace(tool_name="search")
    raw = SimpleNamespace(response="42", sources=[tool])
    norm = LlamaIndexAdapter().normalize_result(raw, None)
    assert norm == {
        "agent_answer": "42",
        "is_fallback": False,
        "tool_calls": [{"name": "search"}],
    }


def test_adapter_normalize_completion_and_unknown():
    adapter = LlamaIndexAdapter()
    assert adapter.normalize_result(SimpleNamespace(text=""), None) == {
        "agent_answer": "",
        "is_fallback": True,
    }
    assert adapter.normalize_result(object(), None) is None


# -- decorators -------------------------------------------------------------


@pytest.mark.parametrize(
    ("decorator", "kind"),
    [
        (query_engine, "CHAIN"),
        (retriever, "RETRIEVER"),
        (chat_engine, "AGENT"),
        (ingestion, "EMBEDDING"),
    ],
)
def test_decorator_span_kind(_setup, decorator, kind):
    @decorator("li-step")
    def step(q):
        return q

    assert step("hi") == "hi"
    span = _spans(_setup)["li-step"]
    assert span.attributes[OPENINFERENCE_SPAN_KIND] == kind


async def test_decorator_bare_async(_setup):
    @query_engine
    async def ask(q):
        return q.upper()

    assert await ask("hi") == "HI"
    assert any("ask" in name for name in _spans(_setup))


# -- callback handler -------------------------------------------------------


def test_handler_query_retrieve_synthesize(_setup):
    h = RagWatchCallbackHandler()
    h.on_event_start("query", {"query_str": "what?"}, event_id="q", parent_id="root")
    h.on_event_start("retrieve", {"query_str": "what?"}, event_id="r", parent_id="q")
    nodes = [_node("a", 0.9, file_name="a.md"), _node("b", 0.7)]
    h.on_event_end("retrieve", {"nodes": nodes}, event_id="r")
    h.on_event_start("synthesize", {"query_str": "what?"}, event_id="s", parent_id="q")
    h.on_event_end("synthesize", {"response": SimpleNamespace(response="yes")}, "s")
    h.on_event_end("query", {"response": "yes"}, event_id="q")

    spans = _spans(_setup)
    query, retrieve, synth = (
        spans["llama_index.query"],
        spans["llama_index.retrieve"],
        spans["llama_index.synthesize"],
    )
    assert retrieve.parent.span_id == query.context.span_id
    assert synth.parent.span_id == query.context.span_id
    assert retrieve.attributes[OPENINFERENCE_SPAN_KIND] == "RETRIEVER"
    assert retrieve.attributes[INPUT_VALUE] == "what?"
    assert retrieve.attributes[RETRIEVAL_CHUNKS_RETURNED] == 2
    assert retrieve.attributes["retrieval.chunk.0.source"] == "a.md"
    assert list(retrieve.attributes[CHUNK_RELEVANCE_SCORES]) == [0.9, 0.7]
    assert synth.attributes[OUTPUT_VALUE] == "yes"
    assert synth.attributes[RESPONSE_LENGTH] == 3


def test_handler_empty_retrieval_records_zero(_setup):
    h = RagWatchCallbackHandler()
    h.on_event_start("retrieve", {"query_str": "x"}, event_id="r")
    h.on_event_end("retrieve", {"nodes": []}, event_id="r")
    span = _spans(_setup)["llama_index.retrieve"]
    assert span.attributes[RETRIEVAL_CHUNKS_RETURNED] == 0


def test_handler_query_embedding_scores_unscored_nodes(_setup):
    h = RagWatchCallbackHandler()
    h.on_event_start("retrieve", {"query_str": "x"}, event_id="r")
    h.on_event_start("embedding", {"serialized": {"model_name": "m"}}, "e", "r")
    h.on_event_end("embedding", {"embeddings": [[1.0, 0.0]]}, event_id="e")
    assert get_query_embedding() == [1.0, 0.0]
    nodes = [_node("a", embedding=[1.0, 0.0]), _node("b", embedding=[0.0, 1.0])]
    h.on_event_end("retrieve", {"nodes": nodes}, event_id="r")

    spans = _spans(_setup)
    emb = spans["llama_index.embedding"]
    assert emb.attributes[OPENINFERENCE_SPAN_KIND] == "EMBEDDING"
    assert emb.attributes[EMBEDDING_MODEL_NAME] == "m"
    assert emb.attributes[EMBEDDING_DIMENSIONS] == 2
    scores = list(spans["llama_index.retrieve"].attributes[CHUNK_RELEVANCE_SCORES])
    assert scores == pytest.approx([1.0, 0.0])


def test_handler_records_exception(_setup):
    h = RagWatchCallbackHandler()
    h.on_event_start("query", {"query_str": "hi"}, event_id="q")
    h.on_event_end("query", {"exception": ValueError("boom")}, event_id="q")
    span = _spans(_setup)["llama_index.query"]
    assert span.attributes[ERROR_TYPE] == "ValueError"
    assert span.attributes[INPUT_VALUE] == "hi"
    assert not span.status.is_ok


def test_handler_skips_llm_and_reparents_children(_setup):
    h = RagWatchCallbackHandler()
    h.on_event_start("query", {"query_str": "q"}, event_id="q")
    h.on_event_start("llm", {"messages": ["hi"]}, event_id="l", parent_id="q")
    h.on_event_start("templating", {}, event_id="t", parent_id="l")
    h.on_event_end("templating", {}, event_id="t")
    h.on_event_end("llm", {"response": "x"}, event_id="l")
    h.on_event_end("query", {"response": "a"}, event_id="q")
    spans = _spans(_setup)
    assert "llama_index.llm" not in spans
    child = spans["llama_index.templating"]
    assert child.parent.span_id == spans["llama_index.query"].context.span_id


def test_handler_function_call_is_tool_span(_setup):
    h = RagWatchCallbackHandler()
    tool = SimpleNamespace(name="search")
    h.on_event_start(
        "function_call", {"function_call": {"q": 1}, "tool": tool}, event_id="f"
    )
    h.on_event_end("function_call", {"function_call_response": "found"}, "f")
    span = _spans(_setup)["llama_index.function_call"]
    assert span.attributes[OPENINFERENCE_SPAN_KIND] == "TOOL"
    assert span.attributes["tool.name"] == "search"
    assert span.attributes[INPUT_VALUE] == '{"q": 1}'
    assert span.attributes[OUTPUT_VALUE] == "found"


def test_handler_does_not_drain_streaming_response(_setup):
    def gen():
        yield "tok"

    stream = SimpleNamespace(response_gen=gen())
    h = RagWatchCallbackHandler()
    h.on_event_start("query", {"query_str": "q"}, event_id="q")
    h.on_event_end("query", {"response": stream}, event_id="q")
    assert list(stream.response_gen) == ["tok"]
    assert OUTPUT_VALUE not in _spans(_setup)["llama_index.query"].attributes


def test_handler_respects_global_auto_track_io_off(_setup, monkeypatch):
    import ragwatch

    cfg = RAGWatchConfig(service_name="t", global_auto_track_io=False)
    monkeypatch.setattr(ragwatch, "_ACTIVE_CONFIG", cfg)
    h = RagWatchCallbackHandler()
    h.on_event_start("query", {"query_str": "secret"}, event_id="q")
    h.on_event_end("query", {"response": "answer"}, event_id="q")
    span = _spans(_setup)["llama_index.query"]
    assert INPUT_VALUE not in span.attributes
    assert OUTPUT_VALUE not in span.attributes
    assert span.attributes[RESPONSE_LENGTH] == 6


def test_handler_does_not_reuse_previous_query_embedding(_setup):
    h = RagWatchCallbackHandler()
    h.on_event_start("retrieve", {"query_str": "a"}, event_id="r1")
    h.on_event_start("embedding", {}, event_id="e1", parent_id="r1")
    h.on_event_end("embedding", {"embeddings": [[1.0, 0.0]]}, event_id="e1")
    h.on_event_end("retrieve", {"nodes": []}, event_id="r1")
    # Second retrieval: unscored nodes and no embedding event of its own.
    h.on_event_start("retrieve", {"query_str": "b"}, event_id="r2")
    nodes = [_node("x", embedding=[1.0, 0.0])]
    h.on_event_end("retrieve", {"nodes": nodes}, event_id="r2")
    spans = [s for s in _setup.get_finished_spans() if s.name.endswith("retrieve")]
    assert CHUNK_RELEVANCE_SCORES not in spans[-1].attributes
    assert spans[-1].attributes[RETRIEVAL_CHUNKS_RETURNED] == 1


def test_decorators_resolve_llamaindex_adapter():
    from ragwatch.instrumentation.decorators import _resolve_adapter

    assert isinstance(_resolve_adapter("llamaindex"), LlamaIndexAdapter)


def test_handler_unknown_end_is_ignored(_setup):
    RagWatchCallbackHandler().on_event_end("query", {}, event_id="missing")
    assert not _setup.get_finished_spans()


async def test_handler_concurrent_queries_do_not_share_spans(_setup):
    h = RagWatchCallbackHandler()

    async def run(i):
        h.on_event_start("query", {"query_str": f"q{i}"}, event_id=f"q{i}")
        h.on_event_start("retrieve", {}, event_id=f"r{i}", parent_id=f"q{i}")
        await asyncio.sleep(0)
        h.on_event_end("retrieve", {"nodes": []}, event_id=f"r{i}")
        h.on_event_end("query", {"response": f"a{i}"}, event_id=f"q{i}")

    await asyncio.gather(*(run(i) for i in range(3)))
    spans = _setup.get_finished_spans()
    queries = {s.attributes[INPUT_VALUE]: s for s in spans if s.name.endswith("query")}
    for s in spans:
        if s.name.endswith("retrieve"):
            parent = next(
                q for q in queries.values() if q.context.span_id == s.parent.span_id
            )
            assert parent is not None
    assert len(queries) == 3


def test_handler_span_is_current_during_event(_setup):
    from opentelemetry import trace as otel_trace

    h = RagWatchCallbackHandler()
    h.on_event_start("query", {"query_str": "q"}, event_id="q")
    current = otel_trace.get_current_span()
    h.on_event_end("query", {"response": "a"}, event_id="q")
    span = _spans(_setup)["llama_index.query"]
    assert current.get_span_context().span_id == span.context.span_id
    assert (
        otel_trace.get_current_span().get_span_context().span_id != span.context.span_id
    )


def test_handler_restores_ambient_query_embedding(_setup):
    h = RagWatchCallbackHandler()
    h.on_event_start("query", {"query_str": "q"}, event_id="q")
    h.on_event_start("embedding", {}, event_id="e", parent_id="q")
    h.on_event_end("embedding", {"embeddings": [[1.0, 0.0]]}, event_id="e")
    assert get_query_embedding() == [1.0, 0.0]
    h.on_event_end("query", {"response": "a"}, event_id="q")
    assert get_query_embedding() is None


def test_handler_keeps_existing_scores_and_fills_missing(_setup):
    h = RagWatchCallbackHandler()
    h.on_event_start("retrieve", {"query_str": "x"}, event_id="r")
    h.on_event_start("embedding", {}, event_id="e", parent_id="r")
    h.on_event_end("embedding", {"embeddings": [[1.0, 0.0]]}, event_id="e")
    nodes = [_node("a", 0.5, embedding=[0.0, 1.0]), _node("b", embedding=[1.0, 0.0])]
    h.on_event_end("retrieve", {"nodes": nodes}, event_id="r")
    scores = list(
        _spans(_setup)["llama_index.retrieve"].attributes[CHUNK_RELEVANCE_SCORES]
    )
    assert scores == pytest.approx([0.5, 1.0])


def test_handler_accepts_dict_values_nodes(_setup):
    h = RagWatchCallbackHandler()
    h.on_event_start("retrieve", {"query_str": "x"}, event_id="r")
    nodes = {"n1": _node("a", 0.9), "n2": _node("b", 0.8)}.values()
    h.on_event_end("retrieve", {"nodes": nodes}, event_id="r")
    assert (
        _spans(_setup)["llama_index.retrieve"].attributes[RETRIEVAL_CHUNKS_RETURNED]
        == 2
    )


def test_handler_no_fallback_score_with_multiple_query_embeddings(_setup):
    h = RagWatchCallbackHandler()
    h.on_event_start("retrieve", {"query_str": "x"}, event_id="r")
    for i, vec in enumerate(([1.0, 0.0], [0.0, 1.0])):
        h.on_event_start("embedding", {}, event_id=f"e{i}", parent_id="r")
        h.on_event_end("embedding", {"embeddings": [vec]}, event_id=f"e{i}")
    h.on_event_end("retrieve", {"nodes": [_node("a", embedding=[1.0, 0.0])]}, "r")
    assert (
        CHUNK_RELEVANCE_SCORES not in _spans(_setup)["llama_index.retrieve"].attributes
    )


def test_multiple_query_embeddings_clear_ambient_embedding(_setup):
    h = RagWatchCallbackHandler()
    h.on_event_start("retrieve", {"query_str": "x"}, event_id="r")
    for i, vec in enumerate(([1.0, 0.0], [0.0, 1.0])):
        h.on_event_start("embedding", {}, event_id=f"e{i}", parent_id="r")
        h.on_event_end("embedding", {"embeddings": [vec]}, event_id=f"e{i}")
    # Ambiguous: core scoring inside this retrieval must not use either one.
    assert get_query_embedding() is None
    h.on_event_start("embedding", {}, event_id="e2", parent_id="r")
    h.on_event_end("embedding", {"embeddings": [[0.5, 0.5]]}, event_id="e2")
    assert get_query_embedding() is None
    h.on_event_end("retrieve", {"nodes": []}, event_id="r")
    assert get_query_embedding() is None


def test_handler_start_only_exception_and_end_trace(_setup):
    h = RagWatchCallbackHandler()
    h.start_trace("t")
    h.on_event_start("query", {"query_str": "q"}, event_id="q")
    h.on_event_start("exception", {"exception": RuntimeError("x")}, "x", "q")
    h.end_trace("t", {"root": ["q"], "q": ["x"]})
    span = _spans(_setup)["llama_index.query"]
    assert span.attributes[ERROR_TYPE] == "RuntimeError"
    assert "llama_index.exception" not in _spans(_setup)


def test_handler_records_processing_failure_event(_setup):
    class Bad:
        def get_content(self):
            raise ValueError("bad node")

    h = RagWatchCallbackHandler()
    h.on_event_start("retrieve", {"query_str": "x"}, event_id="r")
    nodes = [SimpleNamespace(node=Bad(), score=0.5)]
    h.on_event_end("retrieve", {"nodes": nodes}, event_id="r")
    span = _spans(_setup)["llama_index.retrieve"]
    assert [e.name for e in span.events] == ["ragwatch.callback_error"]


def test_handler_keeps_agent_chat_response_output(_setup):
    resp = SimpleNamespace(response="done", response_gen=None, async_response_gen=None)
    h = RagWatchCallbackHandler()
    h.on_event_start("query", {"query_str": "q"}, event_id="q")
    h.on_event_end("query", {"response": resp}, event_id="q")
    assert _spans(_setup)["llama_index.query"].attributes[OUTPUT_VALUE] == "done"


def test_decorator_does_not_drain_streaming_result(_setup):
    def gen():
        yield "tok"

    @query_engine("stream-q")
    def ask(q):
        return SimpleNamespace(response=None, response_gen=gen())

    result = ask("hi")
    assert list(result.response_gen) == ["tok"]
    span = _spans(_setup)["stream-q"]
    assert OUTPUT_VALUE not in span.attributes
    assert span.attributes[INPUT_VALUE]


def test_decorator_records_plain_output(_setup):
    @retriever("plain-r")
    def find(q):
        return "result"

    find("hi")
    assert _spans(_setup)["plain-r"].attributes[OUTPUT_VALUE] == "result"


def test_end_trace_only_finalizes_its_own_events(_setup):
    import asyncio

    h = RagWatchCallbackHandler()
    shared_map = {"root": ["qa", "qb"], "qb": ["rb"]}  # manager-level, shared
    b_started = asyncio.Event()
    a_done = asyncio.Event()

    async def task_a():
        h.start_trace("a")
        h.on_event_start("query", {"query_str": "a"}, event_id="qa")
        await b_started.wait()
        h.end_trace("a", shared_map)
        a_done.set()

    async def task_b():
        h.start_trace("b")
        h.on_event_start("query", {"query_str": "b"}, event_id="qb")
        h.on_event_start("retrieve", {}, event_id="rb", parent_id="qb")
        b_started.set()
        await a_done.wait()
        assert [s.name for s in _setup.get_finished_spans()] == ["llama_index.query"]
        h.on_event_end("retrieve", {"nodes": []}, event_id="rb")
        h.on_event_end("query", {"response": "x"}, event_id="qb")
        h.end_trace("b", shared_map)

    async def main():
        await asyncio.gather(task_a(), task_b())

    asyncio.run(main())
    assert len(_setup.get_finished_spans()) == 3


def test_function_call_output_is_scrubbed(_setup, monkeypatch):
    import ragwatch
    from ragwatch.instrumentation.attribute_policy import AttributePolicy

    cfg = RAGWatchConfig(
        service_name="t", attribute_policy=AttributePolicy(redact_io_keys=["api_key"])
    )
    monkeypatch.setattr(ragwatch, "_ACTIVE_CONFIG", cfg)
    h = RagWatchCallbackHandler()
    h.on_event_start("function_call", {}, event_id="f")
    out = {"function_call_response": {"data": {"api_key": "sk-secret"}}}
    h.on_event_end("function_call", out, "f")
    value = _spans(_setup)["llama_index.function_call"].attributes[OUTPUT_VALUE]
    assert "sk-secret" not in value
    assert "[REDACTED]" in value


def test_streaming_agent_chat_response_is_not_read(_setup):
    class StreamingAgentChatResponse:
        def __init__(self):
            self.response = ""
            self.response_gen = iter(["tok"])

        def __str__(self):  # would drain the stream
            return "".join(self.response_gen)

    resp = StreamingAgentChatResponse()
    h = RagWatchCallbackHandler()
    h.on_event_start("query", {"query_str": "q"}, event_id="q")
    h.on_event_end("query", {"response": resp}, event_id="q")
    assert list(resp.response_gen) == ["tok"]
    assert OUTPUT_VALUE not in _spans(_setup)["llama_index.query"].attributes


def test_function_call_payload_is_scrubbed(_setup, monkeypatch):
    import ragwatch
    from ragwatch.instrumentation.attribute_policy import AttributePolicy

    cfg = RAGWatchConfig(
        service_name="t", attribute_policy=AttributePolicy(redact_io_keys=["api_key"])
    )
    monkeypatch.setattr(ragwatch, "_ACTIVE_CONFIG", cfg)
    h = RagWatchCallbackHandler()
    payload = {"function_call": {"q": "x", "api_key": "sk-secret"}}
    h.on_event_start("function_call", payload, event_id="f")
    h.on_event_end("function_call", {"function_call_response": "ok"}, "f")
    value = _spans(_setup)["llama_index.function_call"].attributes[INPUT_VALUE]
    assert "sk-secret" not in value
    assert "[REDACTED]" in value


def test_callback_input_is_capped(_setup):
    h = RagWatchCallbackHandler()
    h.on_event_start("query", {"query_str": "x" * 10_000}, event_id="q")
    h.on_event_end("query", {}, event_id="q")
    value = _spans(_setup)["llama_index.query"].attributes[INPUT_VALUE]
    assert len(value) < 4200
    assert value.endswith("...[truncated]")


def test_agent_step_is_agent_span_and_top_k_recorded(_setup):
    h = RagWatchCallbackHandler()
    h.on_event_start("agent_step", {}, event_id="a")
    h.on_event_start("reranking", {"top_k": 3}, event_id="r", parent_id="a")
    h.on_event_end("reranking", {"nodes": []}, event_id="r")
    h.on_event_end("agent_step", {}, event_id="a")
    spans = _spans(_setup)
    assert (
        spans["llama_index.agent_step"].attributes[OPENINFERENCE_SPAN_KIND] == "AGENT"
    )
    assert spans["llama_index.reranking"].attributes[RETRIEVAL_TOP_K] == 3


def test_ignored_end_event_creates_no_span(_setup):
    h = RagWatchCallbackHandler(event_ends_to_ignore=["templating"])
    h.on_event_start("query", {"query_str": "q"}, event_id="q")
    h.on_event_start("templating", {}, event_id="t", parent_id="q")
    h.on_event_start("retrieve", {}, event_id="r", parent_id="t")
    h.on_event_end("retrieve", {"nodes": []}, event_id="r")
    h.on_event_end("query", {"response": "a"}, event_id="q")
    spans = _spans(_setup)
    assert "llama_index.templating" not in spans
    assert (
        spans["llama_index.retrieve"].parent.span_id
        == spans["llama_index.query"].context.span_id
    )


def test_start_failure_leaves_span_finishable(_setup):
    class BadQuery:
        def __str__(self):
            raise RuntimeError("boom")

    h = RagWatchCallbackHandler()
    h.on_event_start("query", {"query_str": BadQuery()}, event_id="q")
    h.on_event_end("query", {}, event_id="q")
    assert "llama_index.query" in _spans(_setup)


def test_record_nodes_skips_non_recording_span():
    from opentelemetry.trace import NonRecordingSpan, INVALID_SPAN_CONTEXT

    class Node:
        def get_content(self):
            raise AssertionError("must not materialize")

    from ragwatch.adapters.llamaindex.hooks import record_nodes

    record_nodes(NonRecordingSpan(INVALID_SPAN_CONTEXT), [Node()])


def test_decorator_caps_plain_string_output(_setup):
    from ragwatch.adapters.llamaindex.decorators import _StreamingSafeIO

    from ragwatch.core.tracer import get_tracer

    s = get_tracer().start_span("x")
    _StreamingSafeIO().on_end(s, "y" * 10_000)
    s.end()
    value = _spans(_setup)["x"].attributes[OUTPUT_VALUE]
    assert len(value) < 4200


def test_start_failure_still_restores_ambient_embedding(_setup):
    class BadQuery:
        def __str__(self):
            raise RuntimeError("boom")

    h = RagWatchCallbackHandler()
    h.on_event_start("query", {"query_str": BadQuery()}, event_id="q")
    h.on_event_start("embedding", {}, event_id="e", parent_id="q")
    h.on_event_end("embedding", {"embeddings": [[1.0, 0.0]]}, event_id="e")
    h.on_event_end("query", {}, event_id="q")
    assert get_query_embedding() is None


def test_retrieval_never_scores_against_stale_ambient_embedding(_setup):
    # K5: no query embedding under this retrieval, but a stale one is ambient.
    from ragwatch.core.context import clear_query_embedding, set_query_embedding

    set_query_embedding([1.0, 0.0])
    try:
        h = RagWatchCallbackHandler()
        h.on_event_start("retrieve", {"query_str": "x"}, event_id="r")
        nodes = [_node("a", embedding=[1.0, 0.0])]
        h.on_event_end("retrieve", {"nodes": nodes}, "r")
    finally:
        clear_query_embedding()
    attrs = _spans(_setup)["llama_index.retrieve"].attributes
    assert CHUNK_RELEVANCE_SCORES not in attrs


def test_batch_embedding_is_not_taken_as_query_embedding(_setup):
    # K22: an ingestion-style batch under a retrieval is not the query vector.
    h = RagWatchCallbackHandler()
    h.on_event_start("retrieve", {"query_str": "x"}, event_id="r")
    h.on_event_start("embedding", {}, event_id="e", parent_id="r")
    h.on_event_end("embedding", {"embeddings": [[1.0, 0.0], [0.0, 1.0]]}, "e")
    assert get_query_embedding() is None
    h.on_event_end("retrieve", {"nodes": [_node("a", embedding=[1.0, 0.0])]}, "r")
    attrs = _spans(_setup)["llama_index.retrieve"].attributes
    assert CHUNK_RELEVANCE_SCORES not in attrs


def test_child_of_skipped_llm_reparents_to_traced_ancestor_not_current(_setup):
    # K8: the current span is a sibling, so only explicit re-parenting passes.
    h = RagWatchCallbackHandler()
    h.on_event_start("query", {"query_str": "q"}, event_id="q")
    h.on_event_start("synthesize", {}, event_id="s", parent_id="q")
    h.on_event_start("llm", {}, event_id="l", parent_id="q")
    h.on_event_start("templating", {}, event_id="t", parent_id="l")
    h.on_event_end("templating", {}, event_id="t")
    h.on_event_end("llm", {}, event_id="l")
    h.on_event_end("synthesize", {}, event_id="s")
    h.on_event_end("query", {}, event_id="q")
    spans = _spans(_setup)
    child = spans["llama_index.templating"]
    assert child.parent.span_id == spans["llama_index.query"].context.span_id


def test_strict_mode_reraises_callback_errors(_setup, monkeypatch):
    # K17
    import ragwatch

    class BadQuery:
        def __str__(self):
            raise RuntimeError("boom")

    cfg = RAGWatchConfig(service_name="t", strict_mode=True)
    monkeypatch.setattr(ragwatch, "_ACTIVE_CONFIG", cfg)
    h = RagWatchCallbackHandler()
    with pytest.raises(RuntimeError, match="boom"):
        h.on_event_start("query", {"query_str": BadQuery()}, event_id="q")
    h.on_event_end("query", {}, event_id="q")
    assert "llama_index.query" in _spans(_setup)


def _open_untraced(h, n, prefix="c"):
    for i in range(n):
        h.on_event_start("chunking", {}, event_id=f"{prefix}{i}")


def _evicted(exporter):
    from ragwatch.adapters.llamaindex.hooks import EVICTED_ATTRIBUTE

    return [
        s for s in exporter.get_finished_spans() if s.attributes.get(EVICTED_ATTRIBUTE)
    ]


def test_eviction_sets_marker_on_oldest_untraced_span(_setup):
    # E3
    h = RagWatchCallbackHandler(max_open_events=4)
    _open_untraced(h, 10)
    for i in range(10):
        h.on_event_start("llm", {}, event_id=f"l{i}")
    evicted = _evicted(_setup)
    assert len(evicted) == 6
    assert all(s.name == "llama_index.chunking" for s in evicted)
    assert len(h._events) == 4 and "c9" in h._events and "c0" not in h._events
    assert len(h._skipped) <= 4


def test_cap_value_controls_eviction(_setup):
    # E2
    h = RagWatchCallbackHandler(max_open_events=8)
    _open_untraced(h, 10)
    assert len(_evicted(_setup)) == 2
    h = RagWatchCallbackHandler()
    _open_untraced(h, 500, prefix="d")
    assert len(_evicted(_setup)) == 2  # default cap is far above 500
    with pytest.raises(ValueError):
        RagWatchCallbackHandler(max_open_events=0)


def test_traced_events_are_never_evicted(_setup):
    # E5
    h = RagWatchCallbackHandler(max_open_events=2)
    h.start_trace("t")
    _open_untraced(h, 10, prefix="t")
    assert all(f"t{i}" in h._events for i in range(10))
    assert _evicted(_setup) == []
    h.end_trace("t")


def test_embedding_event_is_not_made_current(_setup):
    # Async embedding batches start every event before awaiting any (#7).
    from opentelemetry import trace as otel_trace

    h = RagWatchCallbackHandler()
    h.on_event_start("query", {"query_str": "q"}, event_id="q")
    query_span = otel_trace.get_current_span()
    for i in range(3):
        h.on_event_start("embedding", {}, event_id=f"e{i}", parent_id="q")
        assert otel_trace.get_current_span() is query_span
    for i in range(3):
        h.on_event_end("embedding", {"embeddings": [[1.0, 0.0]]}, event_id=f"e{i}")
        assert otel_trace.get_current_span() is query_span
    h.on_event_end("query", {}, event_id="q")
    spans = _spans(_setup)
    assert (
        spans["llama_index.embedding"].parent.span_id
        == spans["llama_index.query"].context.span_id
    )


def test_eviction_releases_the_event_context_token(_setup):
    # N9: an evicted event must not keep its token in the live map.
    h = RagWatchCallbackHandler(max_open_events=2)
    _open_untraced(h, 3)
    assert "c0" not in h._events
    assert "c0" not in h._tokens
    assert set(h._tokens) == {"c1", "c2"}


def test_retrieve_event_is_made_current(_setup):
    # N11: only embedding leaves are left unattached.
    from opentelemetry import trace as otel_trace

    before = otel_trace.get_current_span()
    h = RagWatchCallbackHandler()
    h.on_event_start("retrieve", {"query_str": "q"}, event_id="r")
    assert otel_trace.get_current_span().name == "llama_index.retrieve"
    h.on_event_end("retrieve", {"nodes": []}, event_id="r")
    assert otel_trace.get_current_span() is before


def test_only_oldest_untraced_skipped_entries_are_pruned(_setup):
    # N6
    import contextvars

    h = RagWatchCallbackHandler(max_open_events=2)

    def traced():
        h.start_trace("t")  # task-local: the outer context stays untraced
        for i in range(3):
            h.on_event_start("llm", {}, event_id=f"traced{i}")

    contextvars.copy_context().run(traced)
    for i in range(4):
        h.on_event_start("llm", {}, event_id=f"u{i}")
    assert set(h._skipped) == {"traced0", "traced1", "traced2", "u2", "u3"}


def test_evicted_context_is_unwound_once_newer_events_end(_setup):
    # #11: an evicted span must not stay current after the events above it end.
    from opentelemetry import trace as otel_trace

    before = otel_trace.get_current_span()
    h = RagWatchCallbackHandler(max_open_events=2)
    h.on_event_start("query", {}, event_id="q")
    h.on_event_start("retrieve", {}, event_id="r", parent_id="q")
    h.on_event_start("synthesize", {}, event_id="s", parent_id="q")  # evicts q
    h.on_event_start("templating", {}, event_id="t", parent_id="q")  # evicts r
    for event_id, kind in [("t", "templating"), ("s", "synthesize")]:
        h.on_event_end(kind, {}, event_id=event_id)
    assert otel_trace.get_current_span() is before
    h.on_event_end("retrieve", {}, event_id="r")
    h.on_event_end("query", {}, event_id="q")
    assert otel_trace.get_current_span() is before
    assert h._evicted_tokens == {}


def test_evicted_span_that_is_current_is_unwound_at_eviction(_setup):
    # #11: nothing attached above it, so it is detached immediately.
    from opentelemetry import trace as otel_trace

    before = otel_trace.get_current_span()
    h = RagWatchCallbackHandler(max_open_events=1)
    h.on_event_start("query", {}, event_id="q")
    h.on_event_start("embedding", {}, event_id="e", parent_id="q")  # evicts q
    assert otel_trace.get_current_span() is before
    h.on_event_end("embedding", {"embeddings": [[1.0]]}, event_id="e")
    assert otel_trace.get_current_span() is before


async def test_late_end_unwinds_event_evicted_by_another_task(_setup):
    # #11 item 3: task B evicts task A's attached event; B can't detach A's
    # token, so A's own (late) end callback must unwind it.
    import asyncio

    from opentelemetry import trace as otel_trace

    h = RagWatchCallbackHandler(max_open_events=1)
    a_started, b_started = asyncio.Event(), asyncio.Event()

    async def task_a():
        before = otel_trace.get_current_span()
        h.on_event_start("query", {}, event_id="qa")
        a_started.set()
        await b_started.wait()
        assert "qa" not in h._events  # evicted by task B
        h.on_event_end("query", {}, event_id="qa")
        return otel_trace.get_current_span() is before

    async def task_b():
        await a_started.wait()
        h.on_event_start("retrieve", {}, event_id="rb")  # evicts qa
        b_started.set()
        h.on_event_end("retrieve", {"nodes": []}, event_id="rb")

    a_ok, _ = await asyncio.gather(task_a(), task_b())
    assert a_ok
    assert h._evicted_tokens == {}


def test_structured_pydantic_response_is_scrubbed(_setup, monkeypatch):
    # PydanticResponse.response is a model; redaction must see its fields.
    import json

    import ragwatch
    from ragwatch.instrumentation.attribute_policy import AttributePolicy

    class Model:  # duck-typed pydantic v2 model
        def model_dump(self, mode="python"):
            return {"answer": "hi", "api_key": "sk-secret"}

        def __str__(self):
            return json.dumps(self.model_dump())

    class PydanticResponse:
        def __init__(self, response):
            self.response = response

        def __str__(self):
            return str(self.response)

    cfg = RAGWatchConfig(
        service_name="t", attribute_policy=AttributePolicy(redact_io_keys=["api_key"])
    )
    monkeypatch.setattr(ragwatch, "_ACTIVE_CONFIG", cfg)
    h = RagWatchCallbackHandler()
    for i, out in enumerate((PydanticResponse(Model()), Model())):
        h.on_event_start("synthesize", {}, event_id=f"s{i}")
        h.on_event_end("synthesize", {"response": out}, event_id=f"s{i}")
    for span in _setup.get_finished_spans():
        value = span.attributes[OUTPUT_VALUE]
        assert "sk-secret" not in value
        assert "[REDACTED]" in value and "hi" in value


def test_decorator_scrubs_pydantic_result_as_structure(_setup, monkeypatch):
    import ragwatch
    from ragwatch.adapters.llamaindex.decorators import _StreamingSafeIO
    from ragwatch.core.tracer import get_tracer
    from ragwatch.instrumentation.attribute_policy import AttributePolicy

    class Model:  # duck-typed pydantic v2 model
        def model_dump(self, mode="python"):
            return {"answer": "hi", "api_key": "sk-secret"}

    class PydanticResponse:
        def __init__(self, response):
            self.response = response

        def __str__(self):
            return '{"answer": "hi", "api_key": "sk-secret"}'

    cfg = RAGWatchConfig(
        service_name="t", attribute_policy=AttributePolicy(redact_io_keys=["api_key"])
    )
    monkeypatch.setattr(ragwatch, "_ACTIVE_CONFIG", cfg)
    s = get_tracer().start_span("x")
    _StreamingSafeIO().on_end(s, PydanticResponse(Model()))
    s.end()
    value = _spans(_setup)["x"].attributes[OUTPUT_VALUE]
    assert "sk-secret" not in value
    assert "[REDACTED]" in value


def test_strict_mode_start_failure_ends_span_and_restores_context(_setup, monkeypatch):
    import ragwatch
    from opentelemetry import trace as otel_trace

    class BadQuery:
        def __str__(self):
            raise RuntimeError("boom")

    monkeypatch.setattr(
        ragwatch, "_ACTIVE_CONFIG", RAGWatchConfig(service_name="t", strict_mode=True)
    )
    h = RagWatchCallbackHandler()
    before = otel_trace.get_current_span().get_span_context().span_id
    with pytest.raises(RuntimeError, match="boom"):
        h.on_event_start("query", {"query_str": BadQuery()}, event_id="q")
    assert otel_trace.get_current_span().get_span_context().span_id == before
    assert "q" not in h._events
    assert "llama_index.query" in _spans(_setup)
    events = _spans(_setup)["llama_index.query"].events
    assert [e.name for e in events] == ["ragwatch.callback_error"]
    assert events[0].attributes["phase"] == "start"


def test_non_strict_start_failure_keeps_span_open_for_its_end(_setup, monkeypatch):
    import ragwatch

    class BadQuery:
        def __str__(self):
            raise RuntimeError("boom")

    monkeypatch.setattr(
        ragwatch, "_ACTIVE_CONFIG", RAGWatchConfig(service_name="t", strict_mode=False)
    )
    h = RagWatchCallbackHandler()
    h.on_event_start("query", {"query_str": BadQuery()}, event_id="q")
    assert "q" in h._events


def test_tool_name_attribute_is_registered_in_semconv():
    from ragwatch.instrumentation.semconv import (
        STANDARD_ATTRIBUTES,
        TOOL_NAME,
        get_attribute_stability,
    )

    assert TOOL_NAME == "tool.name"
    assert TOOL_NAME in STANDARD_ATTRIBUTES
    assert get_attribute_stability("tool.name") == "standard"


def test_retriever_decorator_records_node_with_score_results(_setup):
    nodes = [_node("alpha text", score=0.9), _node("beta text", score=0.5)]

    @retriever("nodes-r")
    def find(q):
        return nodes

    assert find("hi") is nodes
    attrs = _spans(_setup)["nodes-r"].attributes
    assert attrs[RETRIEVAL_CHUNKS_RETURNED] == 2
    assert attrs["retrieval.chunk.0.content"] == "alpha text"
    assert attrs["retrieval.chunk.1.score"] == 0.5


def test_retriever_decorator_ignores_results_that_are_not_nodes(_setup):
    @retriever("plain-nodes-r")
    def find(q):
        return ["a", "b"]

    find("hi")
    assert RETRIEVAL_CHUNKS_RETURNED not in _spans(_setup)["plain-nodes-r"].attributes


def test_handler_local_query_embedding_respects_dimension_cap(_setup):
    from ragwatch import configure

    configure(RAGWatchConfig(service_name="t", max_embedding_dims=2), _force_flush=True)
    h = RagWatchCallbackHandler()
    h.on_event_start("retrieve", {"query_str": "q"}, event_id="r")
    h.on_event_start("embedding", {}, event_id="e", parent_id="r")
    h.on_event_end("embedding", {"embeddings": [[1.0, 0.0, 5.0, 5.0]]}, event_id="e")
    assert h._query_embeddings["r"] == [1.0, 0.0]


def test_ingestion_decorator_does_not_capture_output_by_default(_setup):
    @ingestion("ing")
    def run():
        return [_node("doc")]

    run()
    span = _spans(_setup)["ing"]
    assert OUTPUT_VALUE not in span.attributes


def test_adapter_skips_completion_normalization_for_streaming_response():
    class StreamingAgentChatResponse:
        response = ""

    assert (
        LlamaIndexAdapter().normalize_result(StreamingAgentChatResponse(), None) is None
    )


def test_fallback_score_uses_equally_capped_node_embedding(_setup, monkeypatch):
    import ragwatch

    monkeypatch.setattr(
        ragwatch,
        "_ACTIVE_CONFIG",
        RAGWatchConfig(service_name="t", max_embedding_dims=2),
    )
    h = RagWatchCallbackHandler()
    h.on_event_start("retrieve", {"query_str": "q"}, event_id="r")
    h.on_event_start("embedding", {}, event_id="e", parent_id="r")
    h.on_event_end("embedding", {"embeddings": [[1.0, 0.0, 5.0]]}, event_id="e")
    node = _node("doc", embedding=[1.0, 0.0, 5.0])
    h.on_event_end("retrieve", {"nodes": [node]}, "r")
    span = _spans(_setup)["llama_index.retrieve"]
    assert span.attributes["retrieval.chunk.0.score"] == 1.0


def test_fallback_score_is_unchanged_when_dimensions_fit(_setup):
    h = RagWatchCallbackHandler()
    h.on_event_start("retrieve", {"query_str": "q"}, event_id="r")
    h.on_event_start("embedding", {}, event_id="e", parent_id="r")
    h.on_event_end("embedding", {"embeddings": [[1.0, 0.0]]}, event_id="e")
    node = _node("doc", embedding=[0.0, 1.0])
    h.on_event_end("retrieve", {"nodes": [node]}, "r")
    span = _spans(_setup)["llama_index.retrieve"]
    assert span.attributes["retrieval.chunk.0.score"] == 0.0


def test_fallback_score_handles_node_embedding_shorter_than_query(_setup):
    h = RagWatchCallbackHandler()
    h.on_event_start("retrieve", {"query_str": "q"}, event_id="r")
    h.on_event_start("embedding", {}, event_id="e", parent_id="r")
    h.on_event_end("embedding", {"embeddings": [[1.0, 0.0, 5.0]]}, event_id="e")
    node = _node("doc", embedding=[1.0, 0.0])
    h.on_event_end("retrieve", {"nodes": [node]}, "r")
    span = _spans(_setup)["llama_index.retrieve"]
    assert span.attributes["retrieval.chunk.0.score"] == 1.0


def _retrieve_in_fresh_context(ignore):
    import contextvars

    callbacks = pytest.importorskip("llama_index.core.callbacks")
    ex = InMemorySpanExporter()
    configure_tracer(RAGWatchConfig(service_name="t", exporter=ex), _force_flush=True)
    cm = callbacks.CallbackManager(
        [RagWatchCallbackHandler(event_starts_to_ignore=ignore)]
    )
    q = cm.on_event_start("query", payload={"query_str": "q"})
    t = cm.on_event_start("templating", parent_id=q)
    fresh = contextvars.Context()
    r = fresh.run(cm.on_event_start, "retrieve", parent_id=t)
    fresh.run(cm.on_event_end, "retrieve", event_id=r, payload={"nodes": []})
    cm.on_event_end("templating", event_id=t)
    cm.on_event_end("query", event_id=q)
    return {s.name: s for s in ex.get_finished_spans()}


def test_child_of_a_start_ignored_event_joins_the_ancestor_trace():
    spans = _retrieve_in_fresh_context(["templating"])
    assert "llama_index.templating" not in spans
    retrieve = spans["llama_index.retrieve"]
    query = spans["llama_index.query"]
    assert retrieve.parent is not None
    assert retrieve.parent.span_id == query.context.span_id
    assert retrieve.context.trace_id == query.context.trace_id


def test_child_of_a_traced_middle_event_keeps_that_parent():
    spans = _retrieve_in_fresh_context([])
    retrieve = spans["llama_index.retrieve"]
    assert retrieve.parent.span_id == spans["llama_index.templating"].context.span_id


def test_retriever_decorator_records_nodes_before_result_transform(_setup):
    from ragwatch.core.span_kinds import SpanKind
    from ragwatch.instrumentation.result_transformers import (
        get_default_transformer_registry,
        reset_default_transformer_registry,
    )

    class ToCount:
        span_kind = SpanKind.RETRIEVER

        def transform(self, context):
            return len(context.raw_result)

    get_default_transformer_registry().register(ToCount())
    try:

        @retriever("transformed-r")
        def find(q):
            return [_node("a", score=0.5), _node("b", score=0.25)]

        assert find("q") == 2
    finally:
        reset_default_transformer_registry()
    span = _spans(_setup)["transformed-r"]
    assert span.attributes[RETRIEVAL_CHUNKS_RETURNED] == 2


def test_retriever_decorator_does_not_consume_a_generator_result(_setup):
    nodes = [_node("a", score=0.5), _node("b", score=0.25)]

    @retriever("gen-r")
    def find(q):
        return (n for n in nodes)

    result = find("q")
    assert [n.node.get_content() for n in result] == ["a", "b"]


def test_retriever_decorator_returns_an_infinite_generator_without_reading_it(_setup):
    def infinite():
        while True:
            yield _node("a", score=0.5)

    @retriever("inf-r")
    def find(q):
        return infinite()

    result = find("q")
    assert next(result).node.get_content() == "a"


def test_only_retriever_decorators_record_node_results(_setup):
    nodes = [_node("a", score=0.5)]

    @ingestion("ing-nodes")
    def ingest():
        return list(nodes)

    @query_engine("qe-nodes")
    def query(q):
        return list(nodes)

    ingest()
    query("q")
    spans = _spans(_setup)
    for name in ("ing-nodes", "qe-nodes"):
        keys = [k for k in spans[name].attributes if k.startswith("retrieval.")]
        assert keys == [], (name, keys)


class StreamingAgentChatResponse:
    def __init__(self, response, sources, is_done):
        self.response = response
        self.sources = sources
        self.is_done = is_done


def test_live_streaming_response_keeps_tool_calls_and_skips_completion():
    raw = StreamingAgentChatResponse("", [SimpleNamespace(tool_name="search")], False)
    norm = LlamaIndexAdapter().normalize_result(raw, None)
    assert norm is not None
    assert "agent_answer" not in norm
    assert norm["tool_calls"] == [{"name": "search"}]


def test_consumed_streaming_response_records_answer_and_tool_calls():
    raw = StreamingAgentChatResponse(
        "hello world", [SimpleNamespace(tool_name="search")], True
    )
    norm = LlamaIndexAdapter().normalize_result(raw, None)
    assert norm is not None
    assert norm["agent_answer"] == "hello world"
    assert norm["is_fallback"] is False
    assert norm["tool_calls"] == [{"name": "search"}]


class _AsyncIterOneShotSync:
    def __init__(self, items):
        self._it = iter(items)

    def __aiter__(self):
        return self

    async def __anext__(self):
        raise StopAsyncIteration

    def __iter__(self):
        return self._it


def test_retriever_decorator_does_not_consume_an_async_iterator_result(_setup):
    nodes = [_node("a", score=0.5), _node("b", score=0.25)]

    @retriever("async-iter-r")
    async def find(q):
        return _AsyncIterOneShotSync(nodes)

    result = asyncio.run(find("q"))
    assert [n.node.get_content() for n in result] == ["a", "b"]


def test_retriever_decorator_records_zero_for_an_empty_result(_setup):
    @retriever("empty-r")
    def find(q):
        return []

    find("q")
    span = _spans(_setup)["empty-r"]
    assert span.attributes[RETRIEVAL_CHUNKS_RETURNED] == 0


def _retrieve_with_secret(exporter, monkeypatch, **cfg):
    import ragwatch

    monkeypatch.setattr(
        ragwatch, "_ACTIVE_CONFIG", RAGWatchConfig(service_name="t", **cfg)
    )
    h = RagWatchCallbackHandler()
    h.on_event_start("retrieve", {"query_str": "q"}, event_id="r")
    h.on_event_end(
        "retrieve", {"nodes": [_node("token sk-abc123 in doc", score=0.5)]}, "r"
    )
    return _spans(exporter)["llama_index.retrieve"]


def test_chunk_content_is_redacted_by_policy_patterns(_setup, monkeypatch):
    from ragwatch.instrumentation.attribute_policy import AttributePolicy

    span = _retrieve_with_secret(
        _setup,
        monkeypatch,
        attribute_policy=AttributePolicy(redact_patterns=["sk-[a-z0-9]+"]),
    )
    assert span.attributes["retrieval.chunk.0.content"] == "[REDACTED]"


def test_chunk_content_is_omitted_when_io_tracking_is_off(_setup, monkeypatch):
    span = _retrieve_with_secret(_setup, monkeypatch, global_auto_track_io=False)
    assert "retrieval.chunk.0.content" not in span.attributes
    assert span.attributes["retrieval.chunk.0.char_count"] == len(
        "token sk-abc123 in doc"
    )


def _query_error(monkeypatch, **cfg):
    import ragwatch

    monkeypatch.setattr(
        ragwatch, "_ACTIVE_CONFIG", RAGWatchConfig(service_name="t", **cfg)
    )
    h = RagWatchCallbackHandler()
    h.on_event_start("query", {"query_str": "q"}, event_id="q")
    h.on_event_end("query", {"exception": RuntimeError("leak sk-abc123")}, "q")


def test_error_messages_are_scrubbed_in_status_and_events(_setup, monkeypatch):
    from opentelemetry.trace import StatusCode

    from ragwatch.instrumentation.attribute_policy import AttributePolicy

    _query_error(
        monkeypatch, attribute_policy=AttributePolicy(redact_patterns=["sk-[a-z0-9]+"])
    )
    span = _spans(_setup)["llama_index.query"]
    assert span.status.status_code == StatusCode.ERROR
    assert "sk-abc123" not in (span.status.description or "")
    assert len(span.events) >= 1
    for event in span.events:
        for value in event.attributes.values():
            assert "sk-abc123" not in str(value)


def test_error_message_is_omitted_when_io_tracking_is_off(_setup, monkeypatch):
    _query_error(monkeypatch, global_auto_track_io=False)
    span = _spans(_setup)["llama_index.query"]
    assert "sk-abc123" not in (span.status.description or "")
    for event in span.events:
        for value in event.attributes.values():
            assert "sk-abc123" not in str(value)


def test_callback_error_event_message_is_scrubbed(_setup, monkeypatch):
    import ragwatch

    from ragwatch.instrumentation.attribute_policy import AttributePolicy

    monkeypatch.setattr(
        ragwatch,
        "_ACTIVE_CONFIG",
        RAGWatchConfig(
            service_name="t",
            attribute_policy=AttributePolicy(redact_patterns=["sk-[a-z0-9]+"]),
        ),
    )

    class Bad:
        def get_content(self):
            raise ValueError("bad sk-abc123")

    h = RagWatchCallbackHandler()
    h.on_event_start("retrieve", {"query_str": "x"}, event_id="r")
    h.on_event_end("retrieve", {"nodes": [SimpleNamespace(node=Bad(), score=0.5)]}, "r")
    span = _spans(_setup)["llama_index.retrieve"]
    events = [e for e in span.events if e.name == "ragwatch.callback_error"]
    assert len(events) == 1
    assert "sk-abc123" not in events[0].attributes["error.message"]


def test_callback_error_event_omits_message_when_io_tracking_is_off(
    _setup, monkeypatch
):
    import ragwatch

    monkeypatch.setattr(
        ragwatch,
        "_ACTIVE_CONFIG",
        RAGWatchConfig(service_name="t", global_auto_track_io=False),
    )

    class Bad:
        def get_content(self):
            raise ValueError("bad sk-abc123")

    h = RagWatchCallbackHandler()
    h.on_event_start("retrieve", {"query_str": "x"}, event_id="r")
    h.on_event_end("retrieve", {"nodes": [SimpleNamespace(node=Bad(), score=0.5)]}, "r")
    span = _spans(_setup)["llama_index.retrieve"]
    events = [e for e in span.events if e.name == "ragwatch.callback_error"]
    assert len(events) == 1
    assert "error.message" not in events[0].attributes
    assert events[0].attributes[ERROR_TYPE] == "ValueError"


def test_error_message_is_kept_when_no_policy_is_configured(_setup):
    h = RagWatchCallbackHandler()
    h.on_event_start("query", {"query_str": "q"}, event_id="q")
    h.on_event_end("query", {"exception": RuntimeError("plain failure")}, "q")
    span = _spans(_setup)["llama_index.query"]
    assert span.status.description == "plain failure"
    events = [e for e in span.events if e.name == "exception"]
    assert events[0].attributes["exception.message"] == "plain failure"
    assert events[0].attributes["exception.type"] == "RuntimeError"


def test_error_message_is_capped_when_no_policy_is_configured(_setup):
    from ragwatch.instrumentation.io_tracker import _MAX_IO_BYTES

    h = RagWatchCallbackHandler()
    h.on_event_start("query", {"query_str": "q"}, event_id="q")
    h.on_event_end("query", {"exception": RuntimeError("x" * 10000)}, "q")
    span = _spans(_setup)["llama_index.query"]
    expected = "x" * (_MAX_IO_BYTES - len("...[truncated]")) + "...[truncated]"
    assert span.status.description == expected
    events = [e for e in span.events if e.name == "exception"]
    assert events[0].attributes["exception.message"] == expected


def test_callback_error_message_is_capped_when_no_policy_is_configured(_setup):
    from ragwatch.instrumentation.io_tracker import _MAX_IO_BYTES

    class Bad:
        def get_content(self):
            raise ValueError("y" * 10000)

    h = RagWatchCallbackHandler()
    h.on_event_start("retrieve", {"query_str": "x"}, event_id="r")
    h.on_event_end("retrieve", {"nodes": [SimpleNamespace(node=Bad(), score=0.5)]}, "r")
    span = _spans(_setup)["llama_index.retrieve"]
    events = [e for e in span.events if e.name == "ragwatch.callback_error"]
    assert len(events) == 1
    assert (
        events[0].attributes["error.message"]
        == "y" * (_MAX_IO_BYTES - len("...[truncated]")) + "...[truncated]"
    )


def test_error_message_keeps_one_marker_when_policy_truncates(_setup, monkeypatch):
    import ragwatch

    from ragwatch.instrumentation.attribute_policy import AttributePolicy

    monkeypatch.setattr(
        ragwatch,
        "_ACTIVE_CONFIG",
        RAGWatchConfig(service_name="t", attribute_policy=AttributePolicy()),
    )
    h = RagWatchCallbackHandler()
    h.on_event_start("query", {"query_str": "q"}, event_id="q")
    h.on_event_end("query", {"exception": RuntimeError("\u0b15" * 3000)}, "q")
    span = _spans(_setup)["llama_index.query"]
    message = span.status.description
    assert message.endswith("...[truncated]")
    assert message.count("...[truncated]") == 1
    assert not message.endswith("....[truncated]")


def test_error_message_cap_counts_utf8_bytes(_setup):
    from ragwatch.instrumentation.io_tracker import _MAX_IO_BYTES

    h = RagWatchCallbackHandler()
    h.on_event_start("query", {"query_str": "q"}, event_id="q")
    h.on_event_end("query", {"exception": RuntimeError("\u0b15" * 3000)}, "q")
    span = _spans(_setup)["llama_index.query"]
    message = span.status.description
    assert message.endswith("...[truncated]")
    body = message.removesuffix("...[truncated]")
    assert len(body.encode("utf-8")) <= _MAX_IO_BYTES
    assert set(body) == {"\u0b15"}
    events = [e for e in span.events if e.name == "exception"]
    assert events[0].attributes["exception.message"] == message


def test_error_message_is_redacted_when_policy_redacts_the_exception_key(
    _setup, monkeypatch
):
    import ragwatch

    from ragwatch.instrumentation.attribute_policy import AttributePolicy

    monkeypatch.setattr(
        ragwatch,
        "_ACTIVE_CONFIG",
        RAGWatchConfig(
            service_name="t",
            attribute_policy=AttributePolicy(redact_keys=["exception"]),
        ),
    )
    h = RagWatchCallbackHandler()
    h.on_event_start("query", {"query_str": "q"}, event_id="q")
    h.on_event_end("query", {"exception": RuntimeError("leak sk-abc123")}, "q")
    span = _spans(_setup)["llama_index.query"]
    assert "sk-abc123" not in (span.status.description or "")
    events = [e for e in span.events if e.name == "exception"]
    assert events[0].attributes["exception.message"] == "[REDACTED]"


def _set_policy(monkeypatch, **policy_kwargs):
    import ragwatch

    from ragwatch.instrumentation.attribute_policy import AttributePolicy

    monkeypatch.setattr(
        ragwatch,
        "_ACTIVE_CONFIG",
        RAGWatchConfig(
            service_name="t", attribute_policy=AttributePolicy(**policy_kwargs)
        ),
    )


def _error_outputs(exporter, span_name):
    span = _spans(exporter)[span_name]
    values = [span.status.description] if span.status.description else []
    for event in span.events:
        for key in ("exception.message", "error.message"):
            if key in event.attributes:
                values.append(event.attributes[key])
    return values


def _run_error_path(path, message):
    h = RagWatchCallbackHandler()
    if path == "end":
        h.on_event_start("query", {"query_str": "q"}, event_id="q")
        h.on_event_end("query", {"exception": RuntimeError(message)}, "q")
        return "llama_index.query"
    if path == "start":
        h.on_event_start("query", {"query_str": "q"}, event_id="q")
        h.on_event_start(
            "exception",
            {"exception": RuntimeError(message)},
            event_id="x",
            parent_id="q",
        )
        h.on_event_end("query", {}, "q")
        return "llama_index.query"

    class Bad:
        def get_content(self):
            raise ValueError(message)

    h.on_event_start("retrieve", {"query_str": "x"}, event_id="r")
    h.on_event_end("retrieve", {"nodes": [SimpleNamespace(node=Bad(), score=0.5)]}, "r")
    return "llama_index.retrieve"


_ERROR_PATHS = ["end", "start", "callback"]


def _chunks_span(exporter):
    from ragwatch.core.tracer import get_tracer

    return get_tracer().start_span("chunks")


class _ChunkDoc:
    def __init__(self, content):
        self.page_content = content
        self.metadata = {}


def test_long_error_message_is_redacted_by_the_exception_key_on_every_path(
    _setup, monkeypatch
):
    _set_policy(monkeypatch, redact_keys=["exception"])
    message = "sk-abc123 " + "x" * 5000
    for path in _ERROR_PATHS:
        name = _run_error_path(path, message)
        values = _error_outputs(_setup, name)
        assert len(values) >= 1, (path, values)
        for value in values:
            assert "sk-abc123" not in value, (path, value[:40])
            assert value == "[REDACTED]", (path, value[:40])
        _setup.clear()


def test_error_message_is_redacted_by_the_error_key(_setup, monkeypatch):
    _set_policy(monkeypatch, redact_keys=["error"])
    for path in _ERROR_PATHS:
        name = _run_error_path(path, "leak sk-abc123")
        values = _error_outputs(_setup, name)
        assert len(values) >= 1, (path, values)
        for value in values:
            assert value == "[REDACTED]", (path, value)
        _setup.clear()


def test_pattern_secret_across_the_error_cap_is_redacted(_setup, monkeypatch):
    _set_policy(monkeypatch, redact_patterns=["sk-a{20}"])
    message = "x" * 4070 + "sk-" + "a" * 20 + " tail"
    name = _run_error_path("end", message)
    for value in _error_outputs(_setup, name):
        assert "sk-a" not in value, value[-40:]
        assert value == "[REDACTED]"


def test_error_message_of_exactly_the_byte_cap_is_kept(_setup):
    from ragwatch.instrumentation.io_tracker import _MAX_IO_BYTES

    message = "x" * _MAX_IO_BYTES
    name = _run_error_path("end", message)
    values = _error_outputs(_setup, name)
    assert values[0] == message
    assert values[1] == message


def test_chunk_secret_across_the_content_cut_is_redacted(_setup, monkeypatch):
    from ragwatch.instrumentation.helpers import record_chunks

    _set_policy(monkeypatch, redact_patterns=["sk-a{20}"])
    content = "x" * 590 + "sk-" + "a" * 20 + " tail"
    span = _chunks_span(_setup)
    record_chunks([(_ChunkDoc(content), 0.5)], span=span)
    span.end()
    stored = _spans(_setup)["chunks"].attributes["retrieval.chunk.0.content"]
    assert "sk-" not in stored, stored[-40:]
    assert stored == "[REDACTED]"


def test_policy_byte_limit_truncates_error_message_on_every_path(_setup, monkeypatch):
    _set_policy(monkeypatch, max_value_bytes=500)
    ran = []
    for path in _ERROR_PATHS:
        ran.append(path)
        name = _run_error_path(path, "y" * 600)
        values = _error_outputs(_setup, name)
        assert len(values) >= 1, (path, values)
        for value in values:
            assert value == "y" * 500 + "...[truncated]", (
                path,
                len(value),
                value[-20:],
            )
        _setup.clear()
    assert ran == ["end", "start", "callback"]
