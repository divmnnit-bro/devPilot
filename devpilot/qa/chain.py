from __future__ import annotations

import re
from dataclasses import dataclass, field

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from .. import config
from ..ingestion.models import CodeChunk
from ..retrieval.vector_search import Retriever
from ..store.vectorstore import SearchHit
from .prompts import SYSTEM_PROMPT, build_user_message

# `path/to/file.py:12-34` or `file.py:12` (the path must contain a dot-extension)
_CITATION = re.compile(r"([\w./\\-]+\.\w+):(\d+)(?:\s*[-–]\s*(\d+))?")


@dataclass
class Answer:
    text: str
    hits: list[SearchHit]
    repo: str
    commit_sha: str
    cited: list[str] = field(default_factory=list)      # citations that match a retrieved chunk
    unverified: list[str] = field(default_factory=list) # citations the model wrote that match nothing


def check_citations(text: str, chunks: list[CodeChunk]) -> tuple[list[str], list[str]]:
    """Split the citations found in `text` into (verified, unverified).

    A citation is verified when its file was retrieved AND its line range overlaps
    a retrieved chunk of that file. This catches invented files and invented lines.
    """
    verified: list[str] = []
    unverified: list[str] = []
    for m in _CITATION.finditer(text):
        path = m.group(1).replace("\\", "/")
        while path.startswith("./"):
            path = path[2:]
        path = path.lstrip("/")
        start = int(m.group(2))
        end = int(m.group(3) or start)
        if end < start:
            start, end = end, start
        label = f"{path}:{start}" if start == end else f"{path}:{start}-{end}"
        ok = any(c.file_path == path and start <= c.end_line and end >= c.start_line for c in chunks)
        bucket = verified if ok else unverified
        if label not in bucket:
            bucket.append(label)
    return verified, unverified


def answer_question(
    question: str,
    retriever: Retriever,
    llm: BaseChatModel,
    repo: str,
    commit_sha: str,
    k: int = config.TOP_K,
) -> Answer:
    """Retrieve the most relevant chunks (with any retriever), ask the model, then check its citations."""
    hits = retriever.search(question, k=k)
    if not hits:
        return Answer("I couldn't find any indexed code to answer that.", [], repo, commit_sha)

    chunks = [h.chunk for h in hits]
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=build_user_message(question, repo, commit_sha, chunks)),
    ]
    reply = llm.invoke(messages)
    text = reply.content if isinstance(reply.content, str) else "".join(
        part.get("text", "") if isinstance(part, dict) else str(part) for part in reply.content
    )
    cited, unverified = check_citations(text, chunks)
    return Answer(text.strip(), hits, repo, commit_sha, cited, unverified)