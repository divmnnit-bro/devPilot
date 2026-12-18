import pytest
from devpilot.ingestion.models import CodeChunk


def make(**overrides):
    base = dict(
        repo="demo", commit_sha="abc123", file_path="src\\auth\\session.py",
        start_line=10, end_line=20, language="python", kind="method",
        symbol_name="refresh", parent_symbol="SessionManager", text="def refresh(self): ...",
    )
    base.update(overrides)
    return CodeChunk(**base)


def test_path_is_normalized():
    assert make().file_path == "src/auth/session.py"


def test_citation_and_header():
    c = make()
    assert c.citation() == "src/auth/session.py:10-20"
    assert c.header == "File: src/auth/session.py | In: SessionManager | Method: refresh"


def test_bad_line_range_rejected():
    with pytest.raises(ValueError):
        make(start_line=30, end_line=20)


def test_metadata_round_trip():
    c = make(parent_symbol=None)
    assert CodeChunk.from_metadata(c.to_metadata(), c.text) == c


def test_id_changes_with_content_and_location():
    assert make().chunk_id == make().chunk_id
    assert make().chunk_id != make(text="changed").chunk_id
    assert make().chunk_id != make(file_path="other.py").chunk_id