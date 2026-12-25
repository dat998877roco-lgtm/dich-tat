"""Model dịch nháp chạy bằng onnxruntime phải cho kết quả như bản numpy."""

from __future__ import annotations

import numpy as np
import pytest

from dichtat.engines.translate import firefox_mt, marian_onnx
from dichtat.engines.translate.marian_onnx import OnnxMarian, Packed, _quantize

DIM, VOCAB, EOS = 16, 40, 0
CONFIG = {
    "dim-emb": str(DIM),
    "transformer-heads": "2",
    "enc-depth": "2",
    "dec-depth": "2",
    "transformer-ffn-depth": "2",
}


def _weights(two_tables: bool) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(7)

    def table(*shape, scale=0.3):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    w = {"decoder_ff_logit_out_b": table(1, VOCAB)}
    if two_tables:
        w |= {"encoder_Wemb": table(VOCAB, DIM), "decoder_Wemb": table(VOCAB, DIM)}
    else:
        w["Wemb"] = table(VOCAB, DIM)

    def linear(name, end, n_in=DIM, n_out=DIM, bias=True):
        w[f"{name}_W{end}"] = table(n_in, n_out)
        if bias:
            w[f"{name}_b{end}"] = table(1, n_out)

    def norm(name):
        w[name + "_scale"] = 1 + table(1, DIM, scale=0.1)
        w[name + "_bias"] = table(1, DIM, scale=0.1)

    for side in ("encoder", "decoder"):
        for i in (1, 2):
            p = f"{side}_l{i}"
            attention = p + ("_self" if side == "encoder" else "_context")
            for end in "qkvo":
                linear(attention, end)
            norm(attention + "_Wo_ln")
            linear(p + "_ffn", "1", DIM, 32)
            linear(p + "_ffn", "2", 32, DIM)
            norm(p + "_ffn_ffn_ln")
            if side == "decoder":
                linear(p + "_rnn", "f")
                linear(p + "_rnn", "", bias=False)
                norm(p + "_rnn_ffn_ln")
    return w


def _numpy_model(w: dict[str, np.ndarray]) -> firefox_mt.MarianModel:
    m = firefox_mt.MarianModel.__new__(firefox_mt.MarianModel)
    m._eos, m._fast = EOS, None
    m._dim, m._heads, m._enc, m._dec, m._ffn_depth = DIM, 2, 2, 2, 2
    m._use_numpy(w)
    m._freq = 1e-4 ** (np.arange(DIM // 2, dtype=np.float32) / (DIM // 2 - 1))
    return m


@pytest.mark.parametrize("two_tables", [False, True])
@pytest.mark.parametrize("words", [None, np.array([0, 1, 2, 5, 7, 11, 30])])
def test_same_states_and_words_as_numpy(two_tables, words):
    w = _weights(two_tables)
    slow = _numpy_model(w)
    fast = OnnxMarian(w, CONFIG, EOS)
    batch = [[5, 6, 7, 8, EOS], [9, EOS], [11, 12, 13, EOS]]
    # Ép các từ đầu cho hai bản đi cùng một đường, rồi để chúng tự chọn từ kế tiếp
    prefixes = [[3, 4, 5, 6, 7], [8, EOS], [2, 2, 9, 9, 9]]
    out_a, states_a, _ = slow._decode(batch, words, prefixes)
    out_b, states_b, ended = fast.decode(batch, words, prefixes)
    assert out_b[1] == out_a[1] == [8] and ended[1]
    for row, keep in ((0, 5), (1, 2), (2, 5)):
        assert out_b[row][:keep] == out_a[row][:keep]
        assert len(states_b[row]) == len(out_b[row]) + ended[row]
        a, b = states_a[row][:keep], states_b[row][:keep]
        assert np.abs(a - b).max() < 0.08 * np.abs(a).max()
        scores = a @ slow._out_t + slow._out_b
        gap = np.sort(scores, axis=1)[:, -1] - scores[np.arange(keep), fast.best(b)]
        assert gap.max() < 0.3  # chỉ khác khi hai từ gần bằng điểm
    if words is not None:
        assert set(out_b[0][5:]) <= set(words)


def test_batch_gives_the_same_words_as_one_by_one():
    fast = OnnxMarian(_weights(False), CONFIG, EOS)
    batch = [[5, 6, 7, 8, EOS], [9, EOS]]
    together = fast.decode(batch, None, [[], []])[0]
    alone = [fast.decode([row], None, [[]])[0][0] for row in batch]
    assert [row[:3] for row in together] == [row[:3] for row in alone]
    assert all(len(row) <= 3 * 5 and 1 not in row for row in together)


def test_seven_bit_weights_when_the_cpu_overflows(monkeypatch):
    assert marian_onnx.weight_top() in (127, 63)

    class Broken:
        def run(self, _names, _feed):
            return [np.full((1, 32), 128.0, np.float32)]

    monkeypatch.setattr(marian_onnx, "_session", lambda model, threads: Broken())
    assert marian_onnx.weight_top() == 63


def test_falls_back_to_numpy_when_the_graph_cannot_be_built(monkeypatch):
    def broken(*_args):
        raise RuntimeError("op lạ")

    monkeypatch.setattr(firefox_mt, "OnnxMarian", broken)
    w = _weights(False)
    m = _numpy_model(w)
    m._fast = m._load_fast(w, CONFIG)
    assert m._fast is None
    assert m._decode([[5, EOS]], None, [[3, EOS]])[0] == [[3]]
    assert m._best(np.zeros((2, DIM), np.float32)).shape == (2,)


def test_eight_bit_weights_from_the_file_are_used_as_they_are():
    plain = _weights(True)
    packed = {
        k: Packed(*_quantize(v, 127)) if "Wemb" in k or v.shape[0] > 1 else v
        for k, v in plain.items()
    }
    table = packed["decoder_Wemb"]
    assert _quantize(table, 127)[0] is table.value
    small, scale = _quantize(table, 63)
    assert np.abs(small).max() <= 63
    assert np.abs(small * scale - table.unpack()).max() <= 0.51 * scale
    batch = [[5, 6, 7, EOS]]
    a, b = (OnnxMarian(w, CONFIG, EOS).decode(batch, None, [[]]) for w in (plain, packed))
    assert a[0] == b[0] and np.allclose(a[1][0], b[1][0])
    slow = _numpy_model(packed)  # đường lùi numpy tự đổi ra số thực
    assert slow._decode(batch, None, [[]])[0][0][:3] == b[0][0][:3]
