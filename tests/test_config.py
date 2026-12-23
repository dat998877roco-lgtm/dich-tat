import pytest

from dichtat import config


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(config.Path, "home", lambda: tmp_path)
    monkeypatch.delenv(config.ENV_API_KEY, raising=False)
    monkeypatch.delenv("DICHTAT_HOME", raising=False)
    return tmp_path


def test_no_key(home):
    assert config.resolve_api_key() is None


def test_file_key(home):
    path = config.save_api_key("  sk-ant-abc123  \n")
    assert path == home / ".dichtat" / "anthropic_api_key"
    assert config.resolve_api_key() == "sk-ant-abc123"
    assert not path.with_suffix(".tmp").exists()


def test_env_wins_over_file(home, monkeypatch):
    config.save_api_key("sk-ant-file")
    monkeypatch.setenv(config.ENV_API_KEY, " sk-ant-env ")
    assert config.resolve_api_key() == "sk-ant-env"


def test_blank_env_and_file_ignored(home, monkeypatch):
    monkeypatch.setenv(config.ENV_API_KEY, "   ")
    (home / ".dichtat").mkdir()
    config.api_key_file().write_text("\n", encoding="utf-8")
    assert config.resolve_api_key() is None


@pytest.mark.parametrize("bad", ["", "   ", "sk-ant a", "sk-ant-aaa" * 2, "sk-ant-" + "x" * 500])
def test_save_rejects_bad(home, bad):
    with pytest.raises(ValueError):
        config.save_api_key(bad)


def test_delete(home):
    assert config.delete_api_key() is False
    config.save_api_key("sk-ant-x")
    assert config.delete_api_key() is True
    assert config.resolve_api_key() is None


def test_translator_uses_resolved_key(home, monkeypatch):
    from dichtat.engines.translate import claude

    config.save_api_key("sk-ant-from-file")
    seen = {}

    class FakeAnthropic:
        def __init__(self, api_key, timeout, max_retries):
            seen["api_key"] = api_key

    monkeypatch.setattr(claude.anthropic, "Anthropic", FakeAnthropic)
    claude.ClaudeTranslator()
    assert seen["api_key"] == "sk-ant-from-file"
    claude.ClaudeTranslator(api_key="sk-ant-explicit")
    assert seen["api_key"] == "sk-ant-explicit"


def test_resolve_rejects_concatenated_file(home):
    (home / ".dichtat").mkdir()
    config.api_key_file().write_text("sk-ant-aaa" * 25, encoding="utf-8")
    with pytest.raises(RuntimeError) as e:
        config.resolve_api_key()
    assert "sk-ant-aaa" not in str(e.value)


def test_gemini_provider_separate(home, monkeypatch):
    monkeypatch.delenv("DICHTAT_GEMINI_API_KEY", raising=False)
    config.save_api_key("sk-ant-one", "anthropic")
    assert config.resolve_api_key("gemini") is None
    path = config.save_api_key("AIzaSyExampleKey1234567890", "gemini")
    assert path.name == "gemini_api_key"
    assert config.resolve_api_key("gemini") == "AIzaSyExampleKey1234567890"
    assert config.resolve_api_key("anthropic") == "sk-ant-one"
    with pytest.raises(ValueError):
        config.api_key_file("openai")


@pytest.mark.parametrize("bad", ["AIzaXYZ123" * 3, "abcabcabcabc", "AIza1AIza2"])
def test_repeated_paste_detected(home, bad):
    assert config.key_problem(bad, "gemini") is not None


def test_masked():
    assert config.masked("AIzaSyExampleKey1234567890") == "AIza...7890"
    assert config.masked("short") == "(key ngắn)"


def test_data_dir_follows_dichtat_home(monkeypatch, tmp_path):
    from pathlib import Path

    from dichtat.config import api_key_file, data_dir
    from dichtat.engines.stt.whisper import models_dir

    monkeypatch.delenv("DICHTAT_HOME", raising=False)
    assert data_dir() == Path.home() / ".dichtat"
    monkeypatch.setenv("DICHTAT_HOME", "   ")  # rỗng: dùng mặc định
    assert data_dir() == Path.home() / ".dichtat"
    target = tmp_path / "M" / "DichTat-data"
    monkeypatch.setenv("DICHTAT_HOME", f"  {target}  ")
    assert data_dir() == target
    assert api_key_file("gemini") == target / "gemini_api_key"
    assert models_dir() == target / "models"
