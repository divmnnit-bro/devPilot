# devPilot

An AI agent for GitHub repositories: codebase Q&A, intelligent debugging, error analysis, and automated fix suggestions.

Built with Python, LangChain, LangGraph, tree-sitter, Chroma and Pydantic.

## Folder architecture

Every `.py` file below is an empty placeholder. The tag in brackets is the milestone where you fill it in.

```
devpilot/
├── README.md
├── requirements.txt
├── .env.example                 # copy to .env, add your keys
├── .gitignore
│
├── devpilot/                    # the Python package
│   ├── __init__.py
│   ├── __main__.py              # lets you run: python -m devpilot   [M1]
│   ├── config.py                # loads .env, holds settings          [M1]
│   ├── llm.py                   # get_chat_model(), provider switch   [M1]
│   ├── cli.py                   # commands: index, ask, debug         [M1]
│   │
│   ├── ingestion/               # repo -> chunks
│   │   ├── repo.py              # clone / locate repo, get commit SHA [M1]
│   │   ├── filters.py           # which files to index                [M1]
│   │   ├── models.py            # CodeChunk (Pydantic)                [M1]
│   │   ├── chunker.py           # tree-sitter AST chunking            [M1]
│   │   └── pipeline.py          # walk -> chunk -> return chunks      [M1]
│   │
│   ├── store/                   # chunks -> vectors
│   │   ├── embeddings.py        # embedding provider switch           [M1]
│   │   ├── vectorstore.py       # Chroma wrapper: add, search         [M1]
│   │   └── manifest.py          # remembers repo, commit, model used  [M1]
│   │
│   ├── retrieval/               # finding the right code
│   │   ├── vector_search.py     # semantic search                     [M2]
│   │   ├── keyword_search.py    # BM25 for exact identifiers          [M2]
│   │   ├── symbol_index.py      # definitions / references lookup     [M2]
│   │   ├── reranker.py          # rerank merged results               [M2]
│   │   ├── hybrid.py            # combine all of the above            [M2]
│   │   └── tools.py             # LangChain tools for the agents      [M2]
│   │
│   ├── qa/                      # codebase question answering
│   │   ├── prompts.py           # system prompt, citation rules       [M1]
│   │   ├── chain.py             # simple retrieve -> answer chain     [M1]
│   │   └── graph.py             # LangGraph Q&A agent                 [M2]
│   │
│   ├── debug/                   # error analysis + fixing
│   │   ├── models.py            # ParsedError, Hypothesis, Patch      [M3]
│   │   ├── stacktrace.py        # deterministic trace parser          [M3]
│   │   ├── state.py             # LangGraph state schema              [M3]
│   │   ├── prompts.py           # hypothesize / localize / patch      [M3]
│   │   ├── nodes.py             # one function per graph node         [M3-M4]
│   │   └── graph.py             # wires nodes, edges, retry loop      [M3-M4]
│   │
│   ├── sandbox/                 # safe patch validation
│   │   ├── patch.py             # apply patch, build diff             [M4]
│   │   └── docker_runner.py     # run tests in a container            [M4]
│   │
│   └── github/                  # GitHub integration
│       ├── client.py            # issues, comments, draft PRs         [M5]
│       └── webhook.py           # trigger on labeled issues           [M5]
│
├── tests/
│   ├── test_filters.py
│   ├── test_chunker.py
│   ├── test_stacktrace.py
│   ├── test_retrieval.py
│   └── fixtures/sample_repo/    # tiny repo used by tests
│
├── evals/                       # how you measure quality  [M2, M6]
│   ├── qa_questions.json        # questions + expected files
│   └── bug_benchmark/           # real fixed bugs as ground truth
│
└── data/                        # cloned repos + Chroma DB (gitignored)
```

## Milestones

1. **M1** Ingestion and basic Q&A with `file:line` citations (CLI)
2. **M2** Hybrid retrieval, symbol index, and the LangGraph Q&A agent, plus a small eval set
3. **M3** Stack trace parser and error analysis (parse, gather context, hypothesize, localize)
4. **M4** Patch generation, Docker sandbox validation, retry loop, human approval
5. **M5** GitHub integration (issues, comments, draft PRs)
6. **M6** UI, tracing, benchmark report, polished README

## Setup

1. Python 3.11+
2. Create and activate a virtual environment in this folder
3. Install the packages in `requirements.txt`
4. Copy `.env.example` to `.env` and fill in your keys
5. Run `git init` and make your first commit

## Rules of the road

- Treat repository content as untrusted input. Never run code from an analyzed repo on your own machine; use the sandbox.
- Never commit `.env` or API keys.
- Tie every answer to a commit SHA and cite `file:line`.


DIVYANK CHAURASIA
