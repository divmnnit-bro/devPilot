import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from devpilot.indexer import ensure_index
from devpilot.ingestion.models import CodeChunk
from devpilot.qa.citations import check_citations, parse_citations
from devpilot.qa.graph import ask_graph
from devpilot.retrieval.tools import CodeToolkit


# ---------- citations ----------

def chunk(path, start, end):
    return CodeChunk(repo="r", commit_sha="c", file_path=path, start_line=start, end_line=end,
                     language="python", kind="function", symbol_name="f", text="x")


def test_parse_citations_formats():
    text = ("See [a/b.py:10-20], also [a/b.py:5] and [a\\b.py:1\u20133] and [./c.py:7-7]. "
            "Not citations: [1] [note] [x:y]. Again [a/b.py:10-20] and reversed [d.py:9-4].")
    got = [c.text for c in parse_citations(text)]
    assert got == ["a/b.py:10-20", "a/b.py:5", "a/b.py:1-3", "c.py:7", "d.py:4-9"]


def test_check_citations_overlap_rules():
    seen = [chunk("a/b.py", 10, 20)]
    ok = lambda cite: not check_citations(f"[{cite}]", seen).invalid
    assert ok("a/b.py:10-20") and ok("a/b.py:15") and ok("a/b.py:1-10") and ok("a/b.py:20-30")
    assert not ok("a/b.py:21-30") and not ok("a/b.py:1-9")
    assert not ok("other.py:10-20")                      # right lines, wrong file


# ---------- a scripted fake model ----------

class ScriptedLLM:
    """Replays prepared replies and records every call: (were tools bound?, messages sent)."""

    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def bind_tools(self, tools):
        return _Bound(self)

    def invoke(self, messages):
        return self._next(False, messages)

    def _next(self, bound, messages):
        self.calls.append((bound, list(messages)))
        return self.replies.pop(0)


class _Bound:
    def __init__(self, parent):
        self.parent = parent

    def invoke(self, messages):
        return self.parent._next(True, messages)


def call(name, args, id_="c1"):
    return {"name": name, "args": args, "id": id_}


def tool_reply(*calls):
    return AIMessage(content="", tool_calls=list(calls))


@pytest.fixture
def toolkit(tmp_path):
    repo = tmp_path / "proj"
    repo.mkdir()
    (repo / "app.py").write_text(
        "def greet(name):\n    return 'hi ' + name\n\n\ndef farewell(name):\n    return 'bye ' + name\n",
        encoding="utf-8")
    (repo / "util.py").write_text("from app import greet\n\n\ndef run():\n    return greet('x')\n", encoding="utf-8")
    handle = ensure_index(str(repo), tmp_path / "data", provider="fake")
    return CodeToolkit.from_store(handle.store)


# ---------- the graph ----------

def test_answers_directly_from_the_first_search(toolkit):
    llm = ScriptedLLM([AIMessage(content="greet returns a greeting [app.py:1-2].")])
    result = ask_graph("what does greet do?", llm, toolkit, repo_name="proj")

    assert result.valid_citations == ["app.py:1-2"] and result.invalid_citations == []
    assert result.tool_rounds == 0 and result.tool_calls == [] and not result.repaired
    bound, sent = llm.calls[0]
    assert bound is True                                       # the model was given the tools
    assert "devPilot" in sent[0].content                       # system prompt first
    assert "Initial search results" in sent[1].content and "greet" in sent[1].content


def test_uses_a_tool_then_answers(toolkit):
    llm = ScriptedLLM([
        tool_reply(call("find_definition", {"name": "greet"})),
        AIMessage(content="It is defined in [app.py:1-2]."),
    ])
    result = ask_graph("where is greet defined?", llm, toolkit)

    assert result.tool_rounds == 1
    assert result.tool_calls == [("find_definition", {"name": "greet"})]
    second_call_messages = llm.calls[1][1]
    assert isinstance(second_call_messages[-1], ToolMessage)   # the tool's result went back to the model
    assert "definition(s) of 'greet'" in second_call_messages[-1].content
    assert result.valid_citations == ["app.py:1-2"]


def test_invented_citation_is_repaired(toolkit):
    llm = ScriptedLLM([
        AIMessage(content="See [nothere.py:1-9]."),
        AIMessage(content="Corrected: [app.py:1-2]."),
    ])
    result = ask_graph("q", llm, toolkit)

    assert result.repaired and result.invalid_citations == []
    assert result.valid_citations == ["app.py:1-2"]
    assert "do not match any code you retrieved: nothere.py:1-9" in llm.calls[1][1][-1].content


def test_citation_that_stays_invented_is_reported(toolkit):
    llm = ScriptedLLM([AIMessage(content="See [nothere.py:1-9]."), AIMessage(content="Still [nothere.py:1-9].")])
    result = ask_graph("q", llm, toolkit)

    assert result.repaired and len(llm.calls) == 2             # one repair attempt, then it stops
    assert result.invalid_citations == ["nothere.py:1-9"]


def test_uncited_answer_is_flagged_not_rejected(toolkit):
    result = ask_graph("q", ScriptedLLM([AIMessage(content="I could not find that in the code.")]), toolkit)
    assert result.uncited and result.invalid_citations == []


def test_tool_budget_forces_a_final_answer(toolkit):
    llm = ScriptedLLM([
        tool_reply(call("search_code", {"query": "a"}, "c1")),
        tool_reply(call("search_code", {"query": "b"}, "c2")),
        AIMessage(content="Best I can say: [app.py:1-2]."),
    ])
    result = ask_graph("q", llm, toolkit, max_steps=2)

    assert result.tool_rounds == 2
    bound, sent = llm.calls[2]
    assert bound is False                                      # last call had NO tools to call
    assert "used all your tool rounds" in sent[-1].content
    assert result.valid_citations == ["app.py:1-2"]


def test_bad_arguments_and_unknown_tools_do_not_crash(toolkit):
    llm = ScriptedLLM([
        tool_reply(call("find_definition", {}, "c1"), call("no_such_tool", {"x": 1}, "c2")),
        AIMessage(content="done [app.py:1-2]"),
    ])
    result = ask_graph("q", llm, toolkit)

    replies = [m for m in llm.calls[1][1] if isinstance(m, ToolMessage)]
    assert "Tool error" in replies[0].content
    assert "Unknown tool 'no_such_tool'" in replies[1].content
    assert result.valid_citations == ["app.py:1-2"]


def test_every_tool_call_gets_a_reply_even_when_there_are_too_many(toolkit):
    many = [call("file_outline", {"path": "app.py"}, f"c{i}") for i in range(6)]
    llm = ScriptedLLM([tool_reply(*many), AIMessage(content="ok")])
    result = ask_graph("q", llm, toolkit)

    replies = [m for m in llm.calls[1][1] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in replies] == [f"c{i}" for i in range(6)]
    assert sum("Skipped" in m.content for m in replies) == 2
    assert len(result.tool_calls) == 4


def test_toolkit_memory_is_cleared_between_questions(toolkit):
    toolkit.search_code("greet")
    assert toolkit.retrieved
    toolkit.reset()
    assert toolkit.retrieved == []