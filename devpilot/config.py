from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent   # the folder that holds README.md

# Load .env from the project root, no matter where the program is started from
load_dotenv(PROJECT_ROOT / ".env")

# Always an absolute path, so it never depends on the terminal's current folder
DATA_DIR = Path(os.getenv("DEVPILOT_DATA_DIR") or PROJECT_ROOT / "data").resolve()

EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "openai").strip().lower()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "").strip()   # empty = provider's default

MAX_FILE_BYTES = int(os.getenv("MAX_FILE_BYTES", "200000"))


EMBED_MAX_PER_MINUTE = int(os.getenv("EMBED_MAX_PER_MINUTE") or 0) or None
# Chat model that answers questions (openai | anthropic | google | ollama | fake)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").strip().lower()
LLM_MODEL = os.getenv("LLM_MODEL", "").strip()   # empty = provider's default

# How many chunks to retrieve for each question
TOP_K = int(os.getenv("TOP_K", "8"))
