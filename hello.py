from devpilot.ingestion.repo import clone_or_open
from devpilot.ingestion.pipeline import ingest_repo

info = clone_or_open("pallets/click")          # or "." for your own project
print(info.name, info.commit_sha[:8])

result = ingest_repo(info)
print(result.files_indexed, "files ->", len(result.chunks), "chunks")
print(dict(result.chunks_by_language))
print("failed:", result.failed)
for c in result.chunks[:5]:
    print(c.kind, c.symbol_name, c.citation())