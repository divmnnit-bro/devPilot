from __future__ import annotations

import argparse
import sys
from typing import Optional, get_args

from . import config, llm
from .indexer import IndexHandle, ensure_index
from .ingestion.repo import RepoError
from .qa.chain import answer_question
from .retrieval.hybrid import HybridSearch
from .retrieval.keyword_search import KeywordIndex
from .retrieval.reranker import HeuristicReranker, LLMReranker
from .retrieval.symbol_index import SymbolIndex
from .retrieval.tools import CodeToolkit
from .retrieval.vector_search import VectorSearch


def _progress(done: int, total: int) -> None:
    print(f"\r  embedding {done}/{total} chunks", end="", file=sys.stderr, flush=True)
    if done == total:
        print(file=sys.stderr)


def _how_found(hit) -> str:
    """'[vector#1 keyword#3]' for fused results, '(score 0.42)' for single-retriever results."""
    found_by = getattr(hit, "found_by", "")
    return f"[{found_by}]" if found_by else f"(score {hit.score:.2f})"


def _open_index(args: argparse.Namespace, force: bool = False) -> IndexHandle:
    handle = ensure_index(
        args.source, data_dir=config.DATA_DIR, provider=args.embedding_provider, model=args.embedding_model,
        force=force, on_progress=_progress,
    )
    repo, m = handle.repo, handle.manifest
    sha = repo.commit_sha[:8] if repo.commit_sha != "local" else "local"
    if handle.reindexed_because:
        print(f"Indexed {repo.name} @ {sha} ({m.files_indexed} files, {m.chunks} chunks) "
              f"- {handle.reindexed_because}")
        if handle.ingest and handle.ingest.failed:
            print(f"  {len(handle.ingest.failed)} file(s) skipped:")
            for f, why in handle.ingest.failed[:5]:
                print(f"    {f}: {why}")
    else:
        print(f"Using existing index of {repo.name} @ {sha} ({m.chunks} chunks)")
    if repo.dirty:
        print("  note: the folder has uncommitted changes, so line numbers match your working copy, "
              "not the commit.")
    return handle


def _retriever(handle: IndexHandle, mode: str, args: argparse.Namespace):
    if mode == "keyword":
        return KeywordIndex.from_store(handle.store)
    if mode == "vector":
        return VectorSearch(handle.store)
    reranker = None   # reranking applies to hybrid search only
    if args.rerank == "heuristic":
        reranker = HeuristicReranker()
    elif args.rerank == "llm":
        reranker = LLMReranker(llm.get_chat_model(args.llm_provider, args.llm_model))
    return HybridSearch.from_store(handle.store, reranker=reranker)


def _warn_if_rerank_failed(retriever) -> None:
    error = getattr(getattr(retriever, "reranker", None), "last_error", None)
    if error:
        print(f"  note: reranking failed, so the search order was kept ({error})", file=sys.stderr)


def cmd_index(args: argparse.Namespace) -> int:
    _open_index(args, force=args.force)
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    handle = _open_index(args)
    chat = llm.get_chat_model(args.llm_provider, args.llm_model)
    retriever = _retriever(handle, args.retrieval, args)
    ans = answer_question(args.question, retriever, chat, handle.repo.name,
                          handle.repo.commit_sha, k=args.k)
    _warn_if_rerank_failed(retriever)

    print("\n" + ans.text + "\n")
    if ans.unverified:
        print("Warning: the answer cites locations that were not in the retrieved code "
              "(possibly invented): " + ", ".join(ans.unverified) + "\n")
    print("Sources:")
    for h in ans.hits:
        cited = " *" if h.chunk.citation() in ans.cited else ""
        sym = f"  {h.chunk.symbol_name}" if h.chunk.symbol_name else ""
        print(f"  {h.chunk.citation()}{sym}  {_how_found(h)}{cited}")
    print(f"\nCommit: {ans.commit_sha}   (* = cited in the answer)")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    """Show raw search results with no LLM, to see what retrieval finds."""
    handle = _open_index(args)
    retriever = _retriever(handle, args.mode, args)
    hits = retriever.search(args.query, k=args.k)
    _warn_if_rerank_failed(retriever)
    if not hits:
        print("\nNo matches.")
        return 0
    print()
    for rank, h in enumerate(hits, 1):
        sym = f"  {h.chunk.symbol_name}" if h.chunk.symbol_name else ""
        print(f"{rank:>2}. {h.chunk.citation()}{sym}  {_how_found(h)}")
    return 0


def cmd_symbol(args: argparse.Namespace) -> int:
    """Where is a function/class defined, and where is it used? (no LLM)"""
    handle = _open_index(args)
    index = SymbolIndex.from_store(handle.store)

    defs = index.find_definitions(args.name)
    print(f"\nDefinitions of {args.name}:")
    if not defs:
        print("  none found")
    for d in defs:
        note = "" if d.match == "exact" else f"  [{d.match} match]"
        print(f"  {d.citation}  {d.kind} {d.qualified_name}{note}")

    refs = index.find_references(args.name)
    print(f"\nReferences ({len(refs)}):")
    if not refs:
        print("  none found")
    for r in refs[:args.limit]:
        where = f"  in {r.container}" if r.container else ""
        kind = "call" if r.is_call else "use "
        print(f"  {r.citation}  {kind}{where}:  {r.text[:90]}")
    if len(refs) > args.limit:
        print(f"  ... and {len(refs) - args.limit} more (use --limit)")
    return 0


def _convert(annotation, text: str):
    """Command-line values are text; turn them into the type the tool expects."""
    if annotation is int or int in get_args(annotation):
        return int(text)
    return text


def cmd_tool(args: argparse.Namespace) -> int:
    """Run one agent tool by hand, to see exactly what an agent would see."""
    handle = _open_index(args)
    tool = {t.name: t for t in CodeToolkit.from_store(handle.store).as_tools()}[args.name]
    fields = tool.args_schema.model_fields
    if len(args.values) > len(fields):
        print(f"error: {args.name} takes {len(fields)} value(s): {', '.join(fields)}", file=sys.stderr)
        return 2
    inputs = {name: _convert(info.annotation, value) for (name, info), value in zip(fields.items(), args.values)}
    print("\n" + tool.invoke(inputs))
    return 0


def cmd_debug(args: argparse.Namespace) -> int:
    print("`debug` arrives in Milestone 3.")
    return 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="devpilot", description="AI agent for GitHub repositories.")
    sub = p.add_subparsers(dest="command", required=True)

    def retrieval_options(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--rerank", choices=["heuristic", "llm", "none"], default="heuristic",
                        help="reorder the best results (hybrid only): heuristic is free, llm costs one model call")
        sp.add_argument("--llm-provider", default=None, help="openai|anthropic|google|ollama|fake")
        sp.add_argument("--llm-model", default=None)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("source", help="local folder, GitHub URL, or owner/name")
        sp.add_argument("--embedding-provider", default=None, help="openai|google|ollama|fake")
        sp.add_argument("--embedding-model", default=None)

    sp = sub.add_parser("index", help="clone and index a repo")
    common(sp)
    sp.add_argument("--force", action="store_true", help="re-index even if the index is fresh")
    sp.set_defaults(func=cmd_index)

    sp = sub.add_parser("ask", help="ask a question about a repo")
    common(sp)
    sp.add_argument("question")
    sp.add_argument("-k", type=int, default=config.TOP_K, help="chunks to retrieve")
    retrieval_options(sp)
    sp.add_argument("--retrieval", choices=["hybrid", "vector", "keyword"], default="hybrid",
                    help="how to find the code the answer is based on")
    sp.set_defaults(func=cmd_ask)

    sp = sub.add_parser("search", help="show raw search results (no LLM)")
    common(sp)
    sp.add_argument("query")
    sp.add_argument("--mode", choices=["hybrid", "vector", "keyword"], default="hybrid")
    retrieval_options(sp)
    sp.add_argument("-k", type=int, default=config.TOP_K, help="results to show")
    sp.set_defaults(func=cmd_search)

    sp = sub.add_parser("symbol", help="find where a function/class is defined and used (no LLM)")
    common(sp)
    sp.add_argument("name", help="e.g. ensure_index or Session.refresh")
    sp.add_argument("--limit", type=int, default=20, help="max references to show")
    sp.set_defaults(func=cmd_symbol)

    sp = sub.add_parser("tool", help="run one agent tool by hand (no LLM)")
    common(sp)
    sp.add_argument("name", choices=["search_code", "find_definition", "find_references", "file_outline", "read_lines"])
    sp.add_argument("values", nargs="*", help="the tool's inputs in order, e.g. read_lines devpilot/cli.py 10 40")
    sp.set_defaults(func=cmd_tool)

    sp = sub.add_parser("debug", help="analyze an error (coming in M3)")
    sp.set_defaults(func=cmd_debug)
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (RepoError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ImportError as exc:
        print(f"error: missing package for the chosen provider ({exc}). "
              f"Install it from requirements.txt.", file=sys.stderr)
        return 2