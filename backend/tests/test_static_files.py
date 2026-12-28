"""The page route must only ever serve files from the built frontend."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import server  # noqa: E402


@pytest.fixture
def dist(tmp_path, monkeypatch):
    root = tmp_path / "dist"
    (root / "assets").mkdir(parents=True)
    (root / "index.html").write_text("page")
    (root / "assets" / "app.js").write_text("js")
    (tmp_path / "secret.txt").write_text("secret")
    (tmp_path / "dist-old").mkdir()
    (tmp_path / "dist-old" / "x.txt").write_text("sibling")
    (root / "link.txt").symlink_to(tmp_path / "secret.txt")
    monkeypatch.setattr(server, "DIST", root)
    return root


def test_serves_files_inside_the_build(dist):
    assert server._dist_file("index.html") == (dist / "index.html").resolve()
    assert server._dist_file("assets/app.js") == (dist / "assets" / "app.js").resolve()


def test_refuses_everything_outside_the_build(dist):
    secret = dist.parent / "secret.txt"
    assert secret.is_file()
    for path in ("../secret.txt", "assets/../../secret.txt", str(secret), "../dist-old/x.txt",
                 "link.txt", "/etc/passwd", "", ".", "assets", "missing.js", "bad\0name", "a" * 5000):
        assert server._dist_file(path) is None, path


def test_the_page_is_always_checked_for_a_newer_build():
    """A cached page would keep loading the scripts of an older build after an update."""
    spa = next(r.endpoint for r in server.app.routes if getattr(r, "path", "") == "/{path:path}")
    for path in ("", "anything"):
        assert spa(path).headers["cache-control"] == "no-cache"
