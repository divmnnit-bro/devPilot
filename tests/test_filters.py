import os
import pytest
from devpilot.ingestion.filters import detect_language, iter_repo_files


def write(root, rel, content="x = 1\n", binary=False):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    if binary:
        p.write_bytes(content)
    else:
        p.write_text(content, encoding="utf-8")


def test_detect_language():
    assert detect_language("a/b.py") == "python"
    assert detect_language("App.TSX") == "tsx"
    assert detect_language("Dockerfile") == "dockerfile"
    assert detect_language("logo.png") is None


def test_keeps_code_and_skips_junk(tmp_path):
    write(tmp_path, "src/app.py")
    write(tmp_path, "README.md", "# hi\n")
    write(tmp_path, "node_modules/lib/index.js")
    write(tmp_path, "package-lock.json", "{}")
    write(tmp_path, "static/app.min.js")
    write(tmp_path, "empty.py", "")
    write(tmp_path, "image.py", b"\x00\x01\x02binary", binary=True)  # NUL byte => binary
    assert list(iter_repo_files(tmp_path)) == ["README.md", "src/app.py"]


def test_respects_gitignore(tmp_path):
    write(tmp_path, ".gitignore", "secrets.py\ngenerated/\n")
    write(tmp_path, "secrets.py")
    write(tmp_path, "generated/out.py")
    write(tmp_path, "keep.py")
    assert list(iter_repo_files(tmp_path)) == ["keep.py"]


def test_skips_large_files(tmp_path):
    write(tmp_path, "big.py", "x = 1\n" * 1000)
    write(tmp_path, "small.py")
    assert list(iter_repo_files(tmp_path, max_file_bytes=100)) == ["small.py"]


def test_skips_symlinks(tmp_path):
    outside = tmp_path / "outside"
    repo = tmp_path / "repo"
    write(outside, "secret.py")
    write(repo, "real.py")
    try:
        os.symlink(outside / "secret.py", repo / "link.py")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not permitted on this system (common on Windows)")
    assert list(iter_repo_files(repo)) == ["real.py"]