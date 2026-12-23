import pytest

from dichtat import config


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(config.Path, "home", lambda: tmp_path)
    monkeypatch.delenv(config.ENV_API_KEY, raising=False)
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
