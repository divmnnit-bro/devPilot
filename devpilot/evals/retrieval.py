from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

from ..ingestion.models import CodeChunk
from ..retrieval.hybrid import HybridSearch
from ..retrieval.keyword_search import KeywordIndex
from ..retrieval.reranker import HeuristicReranker, LLMReranker
from ..retrieval.symbol_index import SymbolIndex
from ..retrieval.vector_search import Retriever, VectorSearch
from ..store.vectorstore import CodeStore, SearchHit

DEFAULT_KS = (1, 3, 5, 8)


# ---------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Question:
    id: str
    question: str
    expected: tuple[str, ...]   # files that hold the answer; finding any of them counts as progress
    category: str = "general"   # e.g. "concept" (plain words) or "identifier" (names a function)


def load_questions(path: str | Path) -> list[Question]:
    """Read the question file. Mistakes in it are reported by question, not as a vague crash."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"{path}: expected a non-empty JSON list of questions")
    questions, seen = [], set()
    for i, item in enumerate(data, 1):
        if not isinstance(item, dict):
            raise ValueError(f"{path}: item {i} is not an object")
        text = str(item.get("question", "")).strip()
        expected = item.get("expected")
        if not text:
            raise ValueError(f"{path}: item {i} has no 'question'")
        if not isinstance(expected, list) or not expected or not all(isinstance(e, str) and e.strip() for e in expected):
            raise ValueError(f"{path}: question {i} ({text[:40]!r}) needs 'expected': a non-empty list of file paths")
        qid = str(item.get("id") or f"q{i}")
        if qid in seen:
            raise ValueError(f"{path}: duplicate question id {qid!r}")
        seen.add(qid)
        questions.append(Question(qid, text, tuple(e.strip() for e in expected), str(item.get("category") or "general")))
    return questions


# ---------------------------------------------------------------------------
# What counts as a correct result
# ---------------------------------------------------------------------------

def _norm(path: str) -> str:
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.strip("/")


def file_matches(path: str, expected: str) -> bool:
    """True if `path` is the expected file. The expected path may be a tail ('store/manifest.py'),
    so the questions keep working if the repo is nested in another folder."""
    p, e = _norm(path), _norm(expected)
    return p == e or p.endswith("/" + e)


def is_eval_file(path: str) -> bool:
    """Files inside a folder named 'evals' are the test itself (questions and answers). They are kept
    out of the search, or the question file would 'find' itself."""
    return "evals" in _norm(path).split("/")[:-1]


def validate_questions(questions: Iterable[Question], chunks: Iterable[CodeChunk]) -> list[str]:
    """Problems with the questions themselves: an expected file that is not in the index scores
    zero for every strategy, which looks like a bad search but is a typo."""
    files = {c.file_path for c in chunks if not is_eval_file(c.file_path)}
    problems = []
    for q in questions:
        for e in q.expected:
            if not any(file_matches(f, e) for f in files):
                problems.append(f"{q.id}: expected file {e!r} is not in the index")
    return problems


# ---------------------------------------------------------------------------
# Retriever wrappers
# ---------------------------------------------------------------------------

class CachedRetriever:
    """Remembers results per query, so each question is embedded once however many strategies use it
    (this keeps the evaluation inside a free-tier embedding quota)."""

    def __init__(self, inner: Retriever, fetch_k: int = 80):
        self.inner, self.fetch_k = inner, fetch_k
        self.calls = 0
        self._cache: dict[str, tuple[int, list[SearchHit]]] = {}

    def search(self, query: str, k: int = 8) -> list[SearchHit]:
        cached = self._cache.get(query)
        if cached is None or (k > cached[0] and len(cached[1]) >= cached[0]):
            fetch = max(k, self.fetch_k)
            self.calls += 1
            cached = (fetch, self.inner.search(query, k=fetch))
            self._cache[query] = cached
        return cached[1][:k]


class WithoutEvalFiles:
    """Drops results that come from the evals folder (asks for extra, so k results are still left)."""

    def __init__(self, inner: Retriever):
        self.inner = inner

    def search(self, query: str, k: int = 8) -> list[SearchHit]:
        hits = self.inner.search(query, k=2 * k + 10)
        return [h for h in hits if not is_eval_file(h.chunk.file_path)][:k]


def build_strategies(store: CodeStore, llm=None) -> dict[str, Retriever]:
    """The retrieval set-ups to compare. The same indexes are shared, so differences come from the strategy only."""
    chunks = [c for c in store.all_chunks() if not is_eval_file(c.file_path)]
    keyword = KeywordIndex(chunks)
    symbols = SymbolIndex(chunks)
    vector = WithoutEvalFiles(CachedRetriever(VectorSearch(store)))

    def hybrid(reranker=None) -> HybridSearch:
        return HybridSearch(vector, keyword, symbols, reranker=reranker)

    strategies: dict[str, Retriever] = {
        "vector": vector,
        "keyword": keyword,
        "hybrid": hybrid(),
        "hybrid+rerank": hybrid(HeuristicReranker()),
    }
    if llm is not None:
        strategies["hybrid+llm-rerank"] = hybrid(LLMReranker(llm))
    return strategies


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

@dataclass
class Outcome:
    """How one strategy did on one question."""
    id: str
    question: str
    category: str
    expected: list[str]
    hit: dict[int, bool]          # k -> at least one expected file in the top k chunks
    recall: dict[int, float]      # k -> share of the expected files found in the top k chunks
    first_rank: Optional[int]     # rank of the first chunk from an expected file (None = not in the top max-k)
    top_files: list[str]          # the first few distinct files returned, to see what it found instead


@dataclass
class Scores:
    n: int
    hit: dict[int, float]
    recall: dict[int, float]
    mrr: float


@dataclass
class StrategyReport:
    name: str
    overall: Scores
    by_category: dict[str, Scores]
    outcomes: list[Outcome]


def score_question(q: Question, ranked_files: Sequence[str], ks: Sequence[int]) -> Outcome:
    """Score one ranked list of result files (one entry per chunk, best first) against the expected files."""
    first_rank = next((i for i, f in enumerate(ranked_files, 1) if any(file_matches(f, e) for e in q.expected)), None)
    hit, recall = {}, {}
    for k in ks:
        top = ranked_files[:k]
        found = {e for e in q.expected if any(file_matches(f, e) for f in top)}
        hit[k] = bool(found)
        recall[k] = len(found) / len(q.expected)
    distinct = list(dict.fromkeys(ranked_files))[:5]
    return Outcome(q.id, q.question, q.category, list(q.expected), hit, recall, first_rank, distinct)


def aggregate(outcomes: Sequence[Outcome], ks: Sequence[int]) -> Scores:
    n = len(outcomes)
    if n == 0:
        return Scores(0, {k: 0.0 for k in ks}, {k: 0.0 for k in ks}, 0.0)
    return Scores(
        n=n,
        hit={k: sum(o.hit[k] for o in outcomes) / n for k in ks},
        recall={k: sum(o.recall[k] for o in outcomes) / n for k in ks},
        mrr=sum((1.0 / o.first_rank) if o.first_rank else 0.0 for o in outcomes) / n,
    )


def evaluate(name: str, retriever: Retriever, questions: Sequence[Question], ks: Sequence[int] = DEFAULT_KS) -> StrategyReport:
    """Run every question through one strategy. Score = which files came back in the top k chunks."""
    ks = sorted(set(ks))
    outcomes = []
    for q in questions:
        hits = retriever.search(q.question, k=ks[-1])
        outcomes.append(score_question(q, [h.chunk.file_path for h in hits], ks))
    by_category = {
        cat: aggregate([o for o in outcomes if o.category == cat], ks)
        for cat in dict.fromkeys(o.category for o in outcomes)
    }
    return StrategyReport(name, aggregate(outcomes, ks), by_category, outcomes)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def format_report(reports: Sequence[StrategyReport], ks: Sequence[int] = DEFAULT_KS) -> str:
    """Markdown tables, ready to paste into the README."""
    ks = sorted(set(ks))
    head = "| strategy | " + " | ".join(f"recall@{k}" for k in ks) + " | MRR |"
    rule = "|---|" + "---|" * (len(ks) + 1)

    def row(label: str, s: Scores) -> str:
        return f"| {label} | " + " | ".join(_pct(s.recall[k]) for k in ks) + f" | {s.mrr:.2f} |"

    lines = [f"All questions ({reports[0].overall.n}):", "", head, rule]
    lines += [row(r.name, r.overall) for r in reports]
    for cat in reports[0].by_category:
        lines += ["", f"{cat} questions ({reports[0].by_category[cat].n}):", "", head, rule]
        lines += [row(r.name, r.by_category[cat]) for r in reports]
    return "\n".join(lines)


def format_misses(report: StrategyReport, k: int) -> str:
    """Questions where the strategy did not find any expected file in the top k, and what it found instead."""
    misses = [o for o in report.outcomes if not o.hit[k]]
    if not misses:
        return f"{report.name}: every question found an expected file in the top {k}."
    lines = [f"{report.name}: {len(misses)} question(s) with no expected file in the top {k}:"]
    for o in misses:
        where = f"first found at rank {o.first_rank}" if o.first_rank else "not found at all"
        lines += [f"  - [{o.id}] {o.question}",
                  f"      expected: {', '.join(o.expected)}  ({where})",
                  f"      got:      {', '.join(o.top_files)}"]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Command line:  python -m devpilot.evals.retrieval <repo> [options]
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    from .. import config
    from ..indexer import ensure_index

    p = argparse.ArgumentParser(description="Measure retrieval quality: recall@k for each strategy.")
    p.add_argument("repo", help="GitHub URL or local folder the questions are about")
    p.add_argument("--questions", default=str(config.PROJECT_ROOT / "evals" / "qa_questions.json"))
    p.add_argument("--ks", default=",".join(map(str, DEFAULT_KS)), help="comma-separated k values")
    p.add_argument("--provider", help="embedding provider (default: from .env)")
    p.add_argument("--model", help="embedding model (default: from .env)")
    p.add_argument("--llm-rerank", action="store_true", help="also test the LLM reranker (one chat call per question)")
    p.add_argument("--misses", metavar="STRATEGY", help="list the missed questions of this strategy (default: the last one)")
    p.add_argument("--out", help="write the full results as JSON to this file")
    args = p.parse_args(argv)

    ks = sorted({int(x) for x in args.ks.split(",") if x.strip()})
    questions = load_questions(args.questions)

    handle = ensure_index(args.repo, provider=args.provider, model=args.model,
                          on_progress=lambda done, total: print(f"\rEmbedding {done}/{total}", end="", file=sys.stderr))
    chunks = handle.store.all_chunks()
    print(f"\nRepo {handle.repo.name} @ {handle.repo.commit_sha[:8]}: {len(chunks)} chunks, "
          f"{len(questions)} questions", file=sys.stderr)

    problems = validate_questions(questions, chunks)
    for problem in problems:
        print(f"WARNING: {problem}", file=sys.stderr)

    llm = None
    if args.llm_rerank:
        from ..llm import get_chat_model
        llm = get_chat_model()
    strategies = build_strategies(handle.store, llm)
    reports = []
    for name, retriever in strategies.items():
        print(f"Evaluating {name} ...", file=sys.stderr)
        reports.append(evaluate(name, retriever, questions, ks))

    print()
    print(format_report(reports, ks))
    chosen = next((r for r in reports if r.name == args.misses), reports[-1])
    print()
    print(format_misses(chosen, ks[-1]))

    if args.out:
        payload = {"repo": handle.repo.name, "commit": handle.repo.commit_sha, "chunks": len(chunks),
                   "ks": ks, "reports": [asdict(r) for r in reports]}
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nFull results written to {args.out}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())