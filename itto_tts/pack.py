"""Gapiring Edge v2 ONNX graphs (int8) -> itts.bin.

The weights keep their values; only the layout changes, to what the AVX2 kernels read in order: int8 matrices become
panels of 4 outputs x 16 inputs, float matrices panels of 16 outputs. The order of the fields is the order in which
`itts_open` (src/itts.c) reads them.

    python -m itto_tts.pack FOLDER_WITH_ONNX OUT.bin
"""
import sys
from pathlib import Path

import numpy as np


class Writer:
    def __init__(self):
        self.buf = bytearray(b"ITTS1\0\0\0" + b"\0" * 56)

    def raw(self, a):
        self.buf += b"\0" * (-len(self.buf) % 64)
        self.buf += np.ascontiguousarray(a).tobytes()

    def f32(self, a):
        self.raw(np.asarray(a, np.float32).reshape(-1))

    def lin(self, w, scale, bias=None):
        """int8 [K, N] -> [N/4][K/16][4][16], then the scales and biases padded to a multiple of 4."""
        k, n = w.shape
        assert k % 16 == 0
        p = (n + 3) // 4 * 4
        full = np.zeros((p, k), np.int8)
        full[:n] = w.T
        self.raw(full.reshape(p // 4, 4, k // 16, 16).transpose(0, 2, 1, 3))
        s = np.zeros(p, np.float32)
        s[:n] = np.broadcast_to(np.asarray(scale, np.float32).reshape(-1), (n,))
        self.f32(s)
        b = np.zeros(p, np.float32)
        if bias is not None:
            b[:n] = np.asarray(bias).reshape(-1)
        self.f32(b)

    def dense(self, g):
        """float32 [K, N] -> [N/16][K][16]."""
        k, n = g.shape
        assert n % 16 == 0
        self.f32(g.reshape(k, n // 16, 16).transpose(1, 0, 2))


def _tensors(graph):
    from onnx import numpy_helper
    return {t.name: numpy_helper.to_array(t) for t in graph.initializer}


def _int8_layers(graph, tensors):
    out = {}
    for n in graph.node:
        if n.op_type == "MatMulInteger":
            weight = n.input[1]
            assert not tensors[n.input[3]].any(), "symmetric weights expected"
            out[n.name.split("/MatMul_quant")[0]] = (tensors[weight], tensors[weight.removesuffix("_quantized") + "_scale"])
    return out


def _backbone(w, graph):
    t = _tensors(graph)
    q = _int8_layers(graph, t)
    w.lin(*q["/input_linear"])
    w.f32(t["fl.bos_emb"])
    for i in range(6):
        p, n = f"fl.transformer.layers.{i}.", f"/transformer/layers.{i}/"
        w.f32(t[p + "norm1.weight"])
        w.f32(t[p + "norm1.bias"])
        w.lin(*q[n + "self_attn/in_proj"])
        w.lin(*q[n + "self_attn/out_proj"])
        w.f32(t[p + "norm2.weight"])
        w.f32(t[p + "norm2.bias"])
        w.lin(*q[n + "linear1"])
        w.lin(*q[n + "linear2"])
    w.f32(t["fl.out_norm.weight"])
    w.f32(t["fl.out_norm.bias"])
    w.lin(*q[next(k for k in q if "out_eos" in k)], t["fl.out_eos.bias"])


def _flow(w, graph):
    t = _tensors(graph)

    def layer(p):
        return t[p + ".weight_quantized"], t[p + ".weight_scale"], t[p + ".bias"]

    def forward(p, x):
        q, s, b = layer(p)
        return x @ (q.astype(np.float64) * s.reshape(1, -1)) + b

    # one flow step always runs from s=0 to t=1, so the time embedding is a constant
    freq, emb = t["onnx::Mul_412"].astype(np.float64), 0
    for i, (v, scale) in enumerate(((0.0, "onnx::Mul_413"), (1.0, "onnx::Mul_415"))):
        h = forward(f"net.time_embed.{i}.mlp.0", np.concatenate([np.cos(v * freq), np.sin(v * freq)]))
        h = forward(f"net.time_embed.{i}.mlp.2", h / (1 + np.exp(-h)))
        emb = emb + h * t[scale] / np.sqrt(h.var(ddof=1) + 1e-5)
    w.f32(emb / 2)
    w.lin(*layer("net.input_proj"))
    w.lin(*layer("net.cond_embed"))
    for i in range(6):
        p = f"net.res_blocks.{i}."
        w.lin(*layer(p + "adaLN_modulation.1"))
        w.f32(t[p + "in_ln.weight"])
        w.f32(t[p + "in_ln.bias"])
        w.lin(*layer(p + "mlp.0"))
        w.lin(*layer(p + "mlp.2"))
    w.lin(*layer("net.final_layer.adaLN_modulation.1"))
    w.lin(*layer("net.final_layer.linear"))


def _decoder(w, graph):
    t = _tensors(graph)
    q = _int8_layers(graph, t)
    w.f32(t["std"])
    w.f32(t["mean"])
    w.f32(t["mimi.quantizer.output_proj.weight"][:, :, 0].T)
    w.f32(t["mimi.upsample.convtr.convtr.weight"][:, 0, :].T)
    for i in range(2):
        p = f"mimi.decoder_transformer.transformer.layers.{i}."

        def g(part):
            return q[next(k for k in q if f"layers.{i}/" in k and part in k)]

        w.f32(t[p + "norm1.weight"])
        w.f32(t[p + "norm1.bias"])
        w.lin(*g("in_proj"))
        w.lin(*g("out_proj"))
        w.f32(t[p + "layer_scale_1.scale"])
        w.f32(t[p + "norm2.weight"])
        w.f32(t[p + "norm2.bias"])
        w.lin(*g("linear1"))
        w.lin(*g("linear2"))
        w.f32(t[p + "layer_scale_2.scale"])

    def conv(name, axes=(2, 1, 0)):
        k, b = t[f"mimi.decoder.model.{name}.weight"], t[f"mimi.decoder.model.{name}.bias"]
        if axes == (2, 1, 0):   # convolution: a row is a window of the input
            w.dense(k.transpose(axes).reshape(-1, k.shape[0]))
        else:                   # transposed convolution: a row of output is a window
            w.dense(k.transpose(axes).reshape(k.shape[0], -1))
        w.f32(b)

    conv("0.conv")
    for a, r in ((2, 3), (5, 6), (8, 9)):
        conv(f"{a}.convtr", (0, 2, 1))
        conv(f"{r}.block.1.conv")
        conv(f"{r}.block.3.conv")
    w.f32(t["mimi.decoder.model.11.conv.weight"].transpose(2, 1, 0).reshape(-1))
    w.f32(t["mimi.decoder.model.11.conv.bias"])


def pack(src, out) -> int:
    import onnx

    def graph(name):
        return onnx.load(str(Path(src) / f"{name}_int8.onnx")).graph

    w = Writer()
    _backbone(w, graph("flow_lm_main"))
    _flow(w, graph("flow_lm_flow"))
    _decoder(w, graph("mimi_decoder"))
    w.raw(_tensors(graph("text_conditioner"))["embed.weight"].astype(np.float16))
    Path(out).write_bytes(w.buf)
    return len(w.buf)


if __name__ == "__main__":
    print(pack(*sys.argv[1:3]), "bytes")
