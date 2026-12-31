"""Chạy model dịch Firefox (Marian, bộ giải mã SSRU) bằng onnxruntime thay cho numpy.

Vì sao: luồng dịch nháp là nút thắt khi cả màn chữ mới hiện cùng lúc. Bản numpy (firefox_mt.py) mất
gần nửa thời gian cho phép nhân ma trận số thực, phần còn lại cho lệnh Python ở mỗi bước giải mã. Ở
đây cả bộ mã hoá lẫn vòng giải mã nằm trong một đồ thị ONNX (op Loop), ma trận nhân bằng số nguyên 8
bit như Firefox, nên Python chỉ gọi một lần cho cả câu.

Đo 25/12 trong container (Xeon 2,3 GHz có VNNI, 1 luồng, câu FLEURS), 4 câu mỗi lượt:
- Anh-Việt 94 -> 19 ms một câu; Nhật-Anh 105 -> 33; Hàn-Anh 126 -> 42; Trung-Anh 108 -> 44;
- điểm so với bản dịch chuẩn ngang bản numpy (Anh-Việt chrF 60,2 và 60,3); 1/5 đến 1/3 số câu khác
  vài chữ vì làm tròn 8 bit. Khoảng số của phép làm tròn tính trên cả lô, nên cùng một câu dịch
  riêng và dịch chung lô cũng có thể khác vài chữ.

Đồ thị dựng lúc nạp model từ chính trọng số đã tải, không tải thêm gì. Gói `onnx` chỉ để ghi tệp nên
không dùng: lớp `_Graph` tự ghi các thông điệp protobuf cần thiết (onnx.proto, Apache-2.0).
"""

from __future__ import annotations

import struct
from collections.abc import Iterable, Mapping, Sequence
from typing import NamedTuple

import numpy as np

_FLOAT, _INT8, _INT64, _BOOL = 1, 3, 7, 9  # TensorProto.DataType
_TYPES = {"float32": _FLOAT, "int8": _INT8, "int64": _INT64, "bool": _BOOL}
_OPSET, _IR = 18, 9
_MS = "com.microsoft"  # tập op riêng của onnxruntime
MAX_STEPS = 800  # số vị trí tính sẵn; firefox_mt cắt câu ở 255 mẩu và cho ra tối đa gấp ba

RECHECK = 8  # số từ đứng đầu được tính lại điểm chính xác khi kiểm shortlist


# ----- ghi protobuf -----
def _varint(n: int) -> bytes:
    n &= (1 << 64) - 1
    out = bytearray()
    while n > 0x7F:
        out.append(n & 0x7F | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)


def _int(field: int, value: int) -> bytes:
    return _varint(field << 3) + _varint(value)


def _bytes(field: int, value: bytes | str) -> bytes:
    data = value.encode() if isinstance(value, str) else value
    return _varint(field << 3 | 2) + _varint(len(data)) + data


def _tensor(name: str, value: np.ndarray) -> bytes:
    dims = b"".join(_int(1, d) for d in value.shape)
    raw = value.astype(value.dtype.newbyteorder("<")).tobytes()
    return dims + _int(2, _TYPES[value.dtype.name]) + _bytes(8, name) + _bytes(9, raw)


def _attribute(name: str, value: int | float | list[int] | bytes) -> bytes:
    if isinstance(value, bytes):  # đồ thị con
        return _bytes(1, name) + _bytes(6, value) + _int(20, 5)
    if isinstance(value, float):
        return _bytes(1, name) + _varint(2 << 3 | 5) + struct.pack("<f", value) + _int(20, 1)
    if isinstance(value, int):
        return _bytes(1, name) + _int(3, value) + _int(20, 2)
    return _bytes(1, name) + b"".join(_int(8, v) for v in value) + _int(20, 7)


def _value(name: str, kind: int, rank: int | None) -> bytes:
    """Khai báo một đầu vào hay đầu ra, độ dài các chiều để ngỏ; `rank` None: không rõ mấy chiều."""
    shape = b"" if rank is None else _bytes(2, b"".join(_bytes(1, b"") for _ in range(rank)))
    return _bytes(1, name) + _bytes(2, _bytes(1, _int(1, kind) + shape))


Port = tuple[str, int, int | None]  # tên, kiểu, số chiều


class _Graph:
    """Gom các nút. Đồ thị con (thân vòng lặp) dùng chung bảng hằng với đồ thị ngoài."""

    def __init__(self, parent: _Graph | None = None) -> None:
        self._nodes: list[bytes] = []
        self._consts: dict[str, bytes] = {} if parent is None else parent._consts
        self._count: list[int] = [0] if parent is None else parent._count

    def const(self, name: str, value: np.ndarray | np.generic) -> str:
        if name not in self._consts:
            self._consts[name] = _tensor(name, np.asarray(value))
        return name

    def number(self, value: float) -> str:
        return self.const(f"f_{value!r}", np.float32(value))

    def ints(self, *values: int) -> str:
        return self.const("i_" + "_".join(map(str, values)), np.array(values, np.int64))

    def nodes(
        self, op: str, inputs: Iterable[str], outputs: Sequence[str], domain: str = "", **attrs
    ) -> None:
        self._nodes.append(
            b"".join(_bytes(1, i) for i in inputs)
            + b"".join(_bytes(2, o) for o in outputs)
            + _bytes(4, op)
            + b"".join(_bytes(5, _attribute(k, v)) for k, v in attrs.items())
            + _bytes(7, domain)
        )

    def op(self, op: str, *inputs: str, domain: str = "", **attrs) -> str:
        self._count[0] += 1
        out = f"t{self._count[0]}"
        self.nodes(op, inputs, [out], domain, **attrs)
        return out

    def body(self, inputs: Sequence[Port], outputs: Sequence[Port], consts: bool = False) -> bytes:
        return (
            b"".join(_bytes(1, n) for n in self._nodes)
            + _bytes(2, "g")
            + (b"".join(_bytes(5, c) for c in self._consts.values()) if consts else b"")
            + b"".join(_bytes(11, _value(*p)) for p in inputs)
            + b"".join(_bytes(12, _value(*p)) for p in outputs)
        )

    def model(self, inputs: Sequence[Port], outputs: Sequence[Port]) -> bytes:
        sets = _bytes(8, _int(2, _OPSET)) + _bytes(8, _bytes(1, _MS) + _int(2, 1))
        return _int(1, _IR) + _bytes(7, self.body(inputs, outputs, consts=True)) + sets


# ----- số nguyên 8 bit -----
class Packed(NamedTuple):
    """Ma trận để nguyên số nguyên 8 bit như trong tệp model: giá trị thật là `value` x `scale`."""

    value: np.ndarray
    scale: np.float32

    @property
    def shape(self) -> tuple[int, ...]:
        return self.value.shape

    @property
    def T(self) -> Packed:  # noqa: N802 - cùng tên với numpy
        return Packed(self.value.T, self.scale)

    def unpack(self) -> np.ndarray:
        return self.value.astype(np.float32) * self.scale


Weight = np.ndarray | Packed


def _quantize(value: Weight, top: int) -> tuple[np.ndarray, np.float32]:
    if isinstance(value, Packed):
        if top >= 127:
            return value
        small = np.round(value.value * np.float32(top / 127)).astype(np.int8)
        return small, np.float32(value.scale * 127 / top)
    scale = np.float32(max(float(np.abs(value).max()), 1e-9) / top)
    return np.round(value / scale).clip(-top, top).astype(np.int8), scale


def _matmul8(g: _Graph, x: str, name: str, weight: Weight, top: int, bias: str | None) -> str:
    quantized, scale = _quantize(weight, top)
    inputs = [x, g.const(name, quantized), g.const(name + "_scale8", scale)]
    inputs += [g.const("zero8", np.int8(0))] + ([] if bias is None else [bias])
    return g.op("DynamicQuantizeMatMul", *inputs, domain=_MS)


def _session(model: bytes, threads: int):  # noqa: ANN202
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, threads)
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False  # giữ thêm khoảng 20 MB mà không nhanh hơn
    opts.log_severity_level = 3
    return ort.InferenceSession(model, opts, providers=["CPUExecutionProvider"])


def weight_top() -> int:
    """Giá trị lớn nhất của trọng số 8 bit mà CPU này nhân không tràn.

    CPU không có lệnh VNNI cộng từng cặp tích vào số 16 bit: 255 x 127 x 2 tràn, kết quả sai hẳn.
    Thử một phép nhân biết trước kết quả; tràn thì dùng trọng số 7 bit (63)."""
    g = _Graph()
    ones = np.ones((256, 32), np.float32)
    out = _matmul8(g, "x", "w", ones, 127, None)
    model = g.model([("x", _FLOAT, 2)], [(out, _FLOAT, 2)])
    got = _session(model, 1).run(None, {"x": np.ones((1, 256), np.float32)})[0]
    return 127 if np.allclose(got, 256.0, rtol=0.01) else 63


# ----- model dịch -----
class OnnxMarian:
    """Bộ mã hoá, vòng giải mã tham lam, và phép chọn từ trên cả bảng từ để kiểm shortlist."""

    def __init__(
        self,
        weights: Mapping[str, Weight],
        config: Mapping[str, str],
        eos: int,
        threads: int = 1,
    ) -> None:
        self._w = weights
        self._dim, self._heads = int(config["dim-emb"]), int(config["transformer-heads"])
        self._enc, self._dec = int(config["enc-depth"]), int(config["dec-depth"])
        self._ffn_depth = int(config["transformer-ffn-depth"])
        self._eos = eos
        self._top = weight_top()
        target = weights["Wemb"] if "Wemb" in weights else weights["decoder_Wemb"]
        bias = weights["decoder_ff_logit_out_b"].reshape(-1).astype(np.float32)
        bias[1] = -1e9  # không cho ra <unk>
        self.vocab = target.shape[0]
        self._run = _session(self._translator(target, bias), threads)
        self._pick = _session(self._picker(target, bias), threads)
        del self._w

    # ----- các lớp, cùng thứ tự phép tính với MarianModel -----
    def _linear(self, g: _Graph, x: str, w: str, b: str | None = None) -> str:
        bias = None if b is None else g.const(b, self._w[b].reshape(-1))
        return _matmul8(g, x, w, self._w[w], self._top, bias)

    def _norm(self, g: _Graph, x: str, name: str) -> str:
        parts = [
            g.const(name + end, self._w[name + end].reshape(-1)) for end in ("_scale", "_bias")
        ]
        return g.op("LayerNormalization", x, *parts, axis=-1, epsilon=1e-6)

    def _split(self, g: _Graph, x: str) -> str:
        shape = g.ints(0, 0, self._heads, self._dim // self._heads)
        return g.op("Transpose", g.op("Reshape", x, shape), perm=[0, 2, 1, 3])

    def _keys(self, g: _Graph, x: str, p: str) -> tuple[str, str]:
        k = self._split(g, self._linear(g, x, p + "_Wk", p + "_bk"))
        v = self._split(g, self._linear(g, x, p + "_Wv", p + "_bv"))
        return g.op("Transpose", k, perm=[0, 1, 3, 2]), v

    def _attend(
        self, g: _Graph, x: str, p: str, keys: tuple[str, str], looks: list[str] | None = None
    ) -> str:
        """looks: nhận thêm tên bảng trọng số chú ý (lô, đầu, hàng, từ nguồn)."""
        q = self._split(g, self._linear(g, x, p + "_Wq", p + "_bq"))
        scale = g.number(float(np.sqrt(self._heads / self._dim)))
        scores = g.op("Add", g.op("Mul", g.op("MatMul", q, keys[0]), scale), "mask")
        share = g.op("Softmax", scores, axis=-1)
        if looks is not None:
            looks.append(share)
        y = g.op("MatMul", share, keys[1])
        y = g.op("Reshape", g.op("Transpose", y, perm=[0, 2, 1, 3]), g.ints(0, 0, self._dim))
        y = g.op("Add", self._linear(g, y, p + "_Wo", p + "_bo"), x)
        return self._norm(g, y, p + "_Wo_ln")

    def _ffn(self, g: _Graph, x: str, p: str) -> str:
        y = x
        for i in range(1, self._ffn_depth + 1):
            y = self._linear(g, y, f"{p}_W{i}", f"{p}_b{i}")
            if i < self._ffn_depth:
                y = g.op("Relu", y)
        return self._norm(g, g.op("Add", y, x), p + "_ffn_ln")

    def _embed(self, g: _Graph, table: str, scale: np.float32, ids: str) -> str:
        """Véc tơ nhúng nhân căn bậc hai số chiều, chưa cộng vị trí."""
        row = g.op("Cast", g.op("Gather", table, ids), to=_FLOAT)
        return g.op("Mul", row, g.number(float(scale) * float(np.sqrt(self._dim))))

    # ----- hai đồ thị -----
    def _translator(self, target: Weight, bias: np.ndarray) -> bytes:
        """ids, mask, words, prefix, steps -> từ được chọn và trạng thái ở mỗi bước, mỗi câu."""
        g = _Graph()
        half = self._dim // 2
        freq = 1e-4 ** (np.arange(half, dtype=np.float32) / (half - 1))
        angle = np.arange(MAX_STEPS, dtype=np.float32)[:, None] * freq
        g.const("position", np.hstack([np.sin(angle), np.cos(angle)]).astype(np.float32))
        table, scale = _quantize(target, 127)
        g.const("target", table)
        source, source_scale = "target", scale
        if "encoder_Wemb" in self._w:
            table, source_scale = _quantize(self._w["encoder_Wemb"], 127)
            source = g.const("source", table)
        shape = g.op("Shape", "ids")
        rows, longest = (g.op("Gather", shape, g.ints(i)) for i in (0, 1))
        x = self._embed(g, source, source_scale, "ids")
        x = g.op("Add", x, g.op("Slice", "position", g.ints(0), longest, g.ints(0)))
        for i in range(1, self._enc + 1):
            p = f"encoder_l{i}"
            x = self._attend(g, x, p + "_self", self._keys(g, x, p + "_self"))
            x = self._ffn(g, x, p + "_ffn")
        layers = range(1, self._dec + 1)
        memory = [self._keys(g, x, f"decoder_l{i}_context") for i in layers]
        # Bảng từ thu nhỏ theo `words`, dùng cho mọi bước
        words = g.op("Cast", g.op("Gather", "target", "words"), to=_FLOAT)
        out_t = g.op("Transpose", g.op("Mul", words, g.number(float(scale))), perm=[1, 0])
        out_b = g.op("Gather", g.const("out_bias", bias), "words")
        zero = g.op(
            "Expand",
            g.number(0.0),
            g.op("Concat", rows, g.ints(1), g.ints(self._dim), axis=0),
        )

        # Một bước giải mã
        b = _Graph(g)
        x = b.op("Add", "y", b.op("Gather", "position", b.op("Reshape", "step", b.ints(1))))
        cells, looks = [], []
        for i in layers:
            p = f"decoder_l{i}"
            gate = b.op("Sigmoid", self._linear(b, x, p + "_rnn_Wf", p + "_rnn_bf"))
            new = b.op("Mul", b.op("Sub", b.number(1.0), gate), self._linear(b, x, p + "_rnn_W"))
            cells.append(b.op("Add", b.op("Mul", gate, f"cell{i}"), new))
            x = self._norm(b, b.op("Add", b.op("Relu", cells[-1]), x), p + "_rnn_ffn_ln")
            x = self._attend(b, x, p + "_context", memory[i - 1], looks)
            x = self._ffn(b, x, p + "_ffn")
        state = b.op("Squeeze", x, b.ints(1))
        # Đầu chú ý thứ nhất của lớp cuối: từ đang viết ứng với từ nguồn nào (xem `links`).
        link = b.op("Gather", looks[-1], b.const("zero64", np.int64(0)), axis=1)
        link = b.op("Squeeze", link, b.ints(1))
        best = b.op("ArgMax", b.op("Add", b.op("MatMul", state, out_t), out_b), axis=1, keepdims=0)
        forced = b.op("Gather", "prefix", "step", axis=0)
        free = b.op("Less", forced, b.const("zero64", np.int64(0)))
        token = b.op("Where", free, b.op("Gather", "words", best), forced)
        eos = b.const("eos", np.int64(self._eos))
        done = b.op("Or", "done", b.op("Equal", token, eos))
        left = b.op("Cast", b.op("Not", done), to=_INT64)
        going = b.op("Greater", b.op("ReduceSum", left, b.ints(0), keepdims=0), "zero64")
        y = b.op("Unsqueeze", self._embed(b, "target", scale, token), b.ints(1))
        states = [(f"cell{i}", _FLOAT, 3) for i in layers]
        body = b.body(
            [("step", _INT64, 0), ("going", _BOOL, 0), ("y", _FLOAT, 3), ("done", _BOOL, 1)]
            + states,
            [(going, _BOOL, 0), (y, _FLOAT, 3), (done, _BOOL, 1)]
            + [(c, _FLOAT, 3) for c in cells]
            + [(token, _INT64, 1), (state, _FLOAT, 2), (link, _FLOAT, 2)],
        )
        g.nodes(
            "Loop",
            ["steps", g.const("true", np.bool_(True)), zero]
            + [g.op("Expand", g.const("false", np.bool_(False)), rows)]
            + [zero] * self._dec,
            ["last_y", "last_done", *(f"last{i}" for i in layers), "tokens", "states", "links"],
            body=body,
        )
        return g.model(
            [("ids", _INT64, 2), ("mask", _FLOAT, 4), ("words", _INT64, 1)]
            + [("prefix", _INT64, 2), ("steps", _INT64, 0)],
            [("tokens", _INT64, 2), ("states", _FLOAT, 3), ("links", _FLOAT, 3)],
        )

    def _picker(self, target: Weight, bias: np.ndarray) -> bytes:
        """state -> từ có điểm cao nhất. Nhân 8 bit cả bảng để lấy vài từ đứng đầu, rồi tính lại
        điểm của chúng y như vòng giải mã: hai từ gần bằng điểm thì hai nơi vẫn chọn một từ."""
        g = _Graph()
        g.const("out_bias", bias)
        scores = _matmul8(g, "state", "target_t", target.T, self._top, "out_bias")
        g.nodes("TopK", [scores, g.ints(RECHECK)], ["score", "top"], axis=1)
        table, scale = _quantize(target, 127)
        rows = g.op("Cast", g.op("Gather", g.const("target", table), "top"), to=_FLOAT)
        rows = g.op("Mul", rows, g.number(float(scale)))
        exact = g.op("MatMul", rows, g.op("Unsqueeze", "state", g.ints(2)))
        exact = g.op("Add", g.op("Squeeze", exact, g.ints(2)), g.op("Gather", "out_bias", "top"))
        at = g.op("ArgMax", exact, axis=1, keepdims=1)
        g.nodes("Squeeze", [g.op("GatherElements", "top", at, axis=1), g.ints(1)], ["best"])
        return g.model([("state", _FLOAT, 2)], [("best", _INT64, 1)])

    # ----- chạy -----
    def best(self, states: np.ndarray) -> np.ndarray:
        """Từ có điểm cao nhất trong cả bảng từ, cho từng trạng thái (n, số chiều)."""
        return self._pick.run(None, {"state": states})[0]

    def decode(
        self, batch: list[list[int]], words: np.ndarray | None, prefixes: list[list[int]]
    ) -> tuple[list[list[int]], list[np.ndarray], list[bool]]:
        """Như MarianModel._decode."""
        longest = max(map(len, batch))
        ids = np.full((len(batch), longest), self._eos, dtype=np.int64)
        mask = np.full((len(batch), 1, 1, longest), -1e9, dtype=np.float32)
        for i, row in enumerate(batch):
            ids[i, : len(row)] = row
            mask[i, ..., : len(row)] = 0.0
        steps = min(MAX_STEPS, max(3 * longest, *map(len, prefixes)))
        prefix = np.full((steps, len(batch)), -1, dtype=np.int64)
        for i, row in enumerate(prefixes):
            prefix[: len(row), i] = row
        if words is None:
            words = np.arange(self.vocab)
        feed = {"ids": ids, "mask": mask, "words": words.astype(np.int64), "prefix": prefix}
        tokens, states = self._run.run(
            ["tokens", "states"], {**feed, "steps": np.array(steps, np.int64)}
        )
        out, kept, ended = [], [], []
        for i in range(len(batch)):
            stop = np.flatnonzero(tokens[:, i] == self._eos)
            n = int(stop[0]) if stop.size else len(tokens)
            out.append(tokens[:n, i].tolist())
            kept.append(states[: n + bool(stop.size), i])
            ended.append(bool(stop.size))
        return out, kept, ended

    def links(self, source: list[int], target: list[int]) -> np.ndarray:
        """Mỗi mẩu của bản dịch có sẵn `target` ứng với mẩu nguồn nào: bảng (đích, nguồn), mỗi hàng
        cộng lại gần bằng 1. Model đọc lại bản dịch đó chứ không tự dịch."""
        ids = np.array([[*source, self._eos]], np.int64)
        forced = np.array([*target, self._eos], np.int64)[:, None]
        feed = {
            "ids": ids,
            "mask": np.zeros((1, 1, 1, ids.shape[1]), np.float32),
            "words": np.array([self._eos], np.int64),
            "prefix": forced,
            "steps": np.array(len(forced), np.int64),
        }
        return self._run.run(["links"], feed)[0][:-1, 0, :-1]
