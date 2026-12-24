"""Mã commit của bản đang chạy, ghi vào nhật ký lúc mở app (version.py)."""

from dichtat import version


def test_commit_read_from_git_folder_without_running_git(tmp_path):
    git = tmp_path / ".git"
    (git / "refs" / "heads").mkdir(parents=True)
    (git / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (git / "refs" / "heads" / "main").write_text("abb1da5f00d\n", encoding="utf-8")
    assert version._git_commit(git) == "abb1da5"
    (git / "refs" / "heads" / "main").unlink()  # nhánh chỉ còn trong packed-refs
    (git / "packed-refs").write_text(
        "# pack-refs with: peeled\nc45849d0123 refs/heads/main\n", encoding="utf-8"
    )
    assert version._git_commit(git) == "c45849d"
    (git / "HEAD").write_text("94e66790000\n", encoding="utf-8")  # HEAD trỏ thẳng commit
    assert version._git_commit(git) == "94e6679"
    assert version._git_commit(tmp_path / "khong-co") is None


def test_version_text_shows_commit_when_known(monkeypatch):
    monkeypatch.setattr(version, "build_commit", lambda: "abb1da5")
    assert version.version_text() == f"{version.__version__} (abb1da5)"
    monkeypatch.setattr(version, "build_commit", lambda: None)
    assert version.version_text() == version.__version__
