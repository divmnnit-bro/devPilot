from __future__ import annotations

import argparse
import sys
from typing import Optional

from . import config, llm
from .indexer import IndexHandle, ensure_index
from .ingestion.repo import RepoError
from .qa.chain import answer_question


def _progress(done: int, total: int) -> None:
    print(f"\r  embedding {done}/{total} chunks", end="", file=sys.stderr, flush=True)
    if done == total:
        print(file=sys.stderr)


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


def cmd_index(args: argparse.Namespace) -> int:
    _open_index(args, force=args.force)
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    handle = _open_index(args)
    chat = llm.get_chat_model(args.llm_provider, args.llm_model)
    ans = answer_question(args.question, handle.store, chat, handle.repo.name,
                          handle.repo.commit_sha, k=args.k)

    print("\n" + ans.text + "\n")
    if ans.unverified:
        print("Warning: the answer cites locations that were not in the retrieved code "
              "(possibly invented): " + ", ".join(ans.unverified) + "\n")
    print("Sources:")
    for h in ans.hits:
        cited = " *" if h.chunk.citation() in ans.cited else ""
        sym = f"  {h.chunk.symbol_name}" if h.chunk.symbol_name else ""
        print(f"  {h.chunk.citation()}{sym}  (score {h.score:.2f}){cited}")
    print(f"\nCommit: {ans.commit_sha}   (* = cited in the answer)")
    return 0


def cmd_debug(args: argparse.Namespace) -> int:
    print("`debug` arrives in Milestone 3.")
    return 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="devpilot", description="AI agent for GitHub repositories.")
    sub = p.add_subparsers(dest="command", required=True)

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
    sp.add_argument("--llm-provider", default=None, help="openai|anthropic|google|ollama|fake")
    sp.add_argument("--llm-model", default=None)
    sp.set_defaults(func=cmd_ask)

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
