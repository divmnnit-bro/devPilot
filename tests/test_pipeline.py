import shutil
import subprocess

import pytest

from devpilot.ingestion.pipeline import ingest_repo
from devpilot.ingestion.repo import RepoError, RepoInfo, clone_or_open, parse_github

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def write(root, rel, content="x = 1\n"):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        p.write_bytes(content)
    else:
        p.write_text(content, encoding="utf-8")


# ---------- repo.py ----------

@pytest.mark.parametrize("source", [
    "https://github.com/pallets/flask",
    "https://github.com/pallets/flask.git",
    "https://github.com/pallets/flask/",
    "pallets/flask",
])
def test_parse_github_accepts(source):
    assert parse_github(source) == ("pallets", "flask")


@pytest.mark.parametrize("source", [
    "https://evil.com/pallets/flask",
    "http://github.com/pallets/flask",
    "git@github.com:pallets/flask.git",
    "not a repo",
    "a/b/c",
    "",
])
def test_parse_github_rejects(source):
    assert parse_github(source) is None


def test_unknown_source_raises(tmp_path):
    with pytest.raises(RepoError):
        clone_or_open("definitely not a repo", tmp_path)


def test_local_folder_without_git(tmp_path):
    repo_dir = tmp_path / "proj"
    write(repo_dir, "a.py")
    info = clone_or_open(str(repo_dir), tmp_path / "data")
    assert info.name == "proj" and info.commit_sha == "local" and info.path == repo_dir.resolve()


@needs_git
def test_local_git_repo_gets_commit_sha(tmp_path):
    repo_dir = tmp_path / "proj"
    write(repo_dir, "a.py")
    run = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a],
                                    cwd=repo_dir, check=True, capture_output=True)
    run("init")
    run("add", ".")
    run("commit", "-m", "init")
    info = clone_or_open(str(repo_dir), tmp_path / "data")
    assert len(info.commit_sha) == 40


# ---------- pipeline.py ----------

def make_info(path):
    return RepoInfo(name="demo", path=path.resolve(), commit_sha="abc123", source=str(path))


def test_ingest_repo_end_to_end(tmp_path):
    write(tmp_path, "src/app.py", "def run():\n    return 1\n")
    write(tmp_path, "README.md", "# Demo\n")
    write(tmp_path, "node_modules/x/index.js", "function z() {}\n")

    result = ingest_repo(make_info(tmp_path))

    assert result.files_indexed == 2
    assert result.failed == []
    paths = {c.file_path for c in result.chunks}
    assert paths == {"src/app.py", "README.md"}
    assert all(c.repo == "demo" and c.commit_sha == "abc123" for c in result.chunks)
    assert result.chunks_by_language["python"] == 1
    fn = [c for c in result.chunks if c.symbol_name == "run"][0]
    assert fn.citation() == "src/app.py:1-2"


def test_one_bad_file_does_not_stop_the_run(tmp_path):
    write(tmp_path, "good.py", "def ok():\n    return 1\n")
    write(tmp_path, "bad.py", b"\xff\xfe\xfa not valid utf-8 \xff")   # no NUL byte, but undecodable

    result = ingest_repo(make_info(tmp_path))

    assert result.files_indexed == 1
    assert [f for f, _ in result.failed] == ["bad.py"]
    assert any(c.symbol_name == "ok" for c in result.chunks)