"""Lọc nhạc nền trước VAD (GTCRN): tải model an toàn, quay về VAD thường khi thiếu model."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from dichtat.app.dialogue_test import mix_music, synth_music
from dichtat.engines.audio import denoise
from dichtat.engines.audio.vad import EnergyVad, SileroVad, default_vad, silero_model_path

# Model thật (535 KB, MIT) không nằm trong kho: đặt biến này để chạy các bài cần model.
REAL_MODEL = os.environ.get("DICHTAT_TEST_GTCRN", "")


def test_install_model_checks_hash_and_leaves_nothing_on_error(tmp_path):
    target = tmp_path / "models" / "gtcrn" / "gtcrn_simple.onnx"
    good = b"model bytes"

    def fetch(data):
        return lambda url, dest: dest.write_bytes(data)

    with pytest.raises(OSError, match="sai mã"):
        denoise.install_model(target, sha256=hashlib.sha256(good).hexdigest(), fetch=fetch(b"x"))
    assert not target.exists() and list(target.parent.iterdir()) == []
    denoise.install_model(target, sha256=hashlib.sha256(good).hexdigest(), fetch=fetch(good))
    assert target.read_bytes() == good


def test_ensure_model_offline_returns_none_and_existing_model_needs_no_download(tmp_path):
    target = tmp_path / "gtcrn_simple.onnx"

    def offline(url, dest):
        raise OSError("mất mạng")

    assert denoise.ensure_model(target, fetch=offline) is None
    target.write_bytes(b"x")
    assert denoise.ensure_model(target, fetch=offline) == target


@pytest.mark.skipif(silero_model_path() is None, reason="chưa cài faster-whisper")
def test_broken_denoise_model_falls_back_to_plain_silero(tmp_path):
    bad = tmp_path / "gtcrn_simple.onnx"
    bad.write_bytes(b"not onnx")
    assert isinstance(default_vad(denoise=bad), SileroVad)
    assert isinstance(default_vad(), SileroVad)


@pytest.mark.skipif(not REAL_MODEL or silero_model_path() is None, reason="không có model GTCRN")
def test_denoised_vad_scores_frames_and_resets():
    vad = default_vad(denoise=Path(REAL_MODEL))
    assert isinstance(vad, denoise.DenoisedVad)
    rng = np.random.default_rng(0)
    probs = [vad(rng.standard_normal(512).astype(np.float32) * 0.05) for _ in range(20)]
    assert all(0.0 <= p <= 1.0 for p in probs)
    vad.reset()
    with pytest.raises(ValueError):
        vad(np.zeros(100, dtype=np.float32))


def test_energy_vad_is_used_when_silero_missing(monkeypatch):
    import dichtat.engines.audio.vad as vad_mod

    monkeypatch.setattr(vad_mod, "silero_model_path", lambda: None)
    assert isinstance(vad_mod.default_vad(denoise=Path("x.onnx")), EnergyVad)


def test_music_mixed_at_requested_level_over_speech():
    sr = 16000
    t = np.arange(4 * sr) / sr
    speech = np.zeros(t.size, dtype=np.float32)
    speech[sr : 3 * sr] = 0.1 * np.sin(2 * np.pi * 180 * t[sr : 3 * sr])  # "tiếng nói" 2 s
    music = synth_music(t.size)
    assert music.shape == t.shape and abs(float(np.sqrt(np.mean(music**2))) - 1.0) < 1e-3
    assert np.array_equal(music, synth_music(t.size))  # cùng hạt giống: lặp lại được
    mixed = mix_music(speech, 6.0)
    ratio = float(
        np.sqrt(np.mean((mixed - speech) ** 2)) / np.sqrt(np.mean(speech[sr : 3 * sr] ** 2))
    )
    assert abs(20 * np.log10(ratio) - 6.0) < 0.5
