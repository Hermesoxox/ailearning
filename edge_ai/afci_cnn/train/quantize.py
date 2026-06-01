"""后量化为对称 int8（逐张量），并提供与设备端 C 引擎逐位一致的整数推理。

定点 requant 采用标准的 (mult:int32, rshift) + RoundingDivideByPOT 方案，
Python 用任意精度整数、C 用 int64，二者按同一公式实现 -> 逐位相同。
"""
import numpy as np
import math
import config as C


# ---------- 定点工具 ----------
def real_to_mult_shift(M):
    """M (>0, 一般 <1) -> (mult in [2^30,2^31), rshift>=0)，使 round(acc*M)=RDPOT(acc*mult, rshift)。"""
    if M == 0:
        return 0, 31
    mant, shift = math.frexp(M)          # M = mant * 2^shift, mant in [0.5,1)
    mult = int(round(mant * (1 << 31)))
    if mult == (1 << 31):
        mult //= 2
        shift += 1
    rshift = 31 - shift
    assert 0 < mult < (1 << 31)
    assert rshift >= 0, "rshift<0 (M>=1?) M=%g" % M
    return mult, rshift


def rdpot(v, e):
    """RoundingDivideByPOT：四舍五入（就近、半数远离零）的右移。v 为 numpy int64 数组或标量。"""
    v = np.asarray(v, dtype=np.int64)
    bias = np.int64(1) << np.int64(e - 1)
    pos = (v + bias) >> np.int64(e)
    neg = -(((-v) + bias) >> np.int64(e))
    return np.where(v >= 0, pos, neg).astype(np.int64)


def quantize_weights(W):
    s = float(np.max(np.abs(W))) / 127.0
    if s == 0:
        s = 1e-8
    q = np.clip(np.round(W / s), -127, 127).astype(np.int32)
    return q, s


# ---------- 校准 ----------
def calibrate(model, Xcal):
    """跑 float 前向，收集各激活的 maxabs，得到各层 int8 定标。"""
    P = model.P
    from cnn_numpy import conv1d_forward, relu_forward, gap_forward
    a1, _ = conv1d_forward(Xcal, P["W1"], P["b1"], C.C1_STRIDE)
    r1, _ = relu_forward(a1)
    a2, _ = conv1d_forward(r1, P["W2"], P["b2"], C.C2_STRIDE)
    r2, _ = relu_forward(a2)
    g, _ = gap_forward(r2)

    def sc(arr):
        m = float(np.max(np.abs(arr)))
        return (m / 127.0) if m > 0 else 1e-8

    Sx0 = min(sc(Xcal), C.ACT_CLIP / 127.0)   # 输入定标，受 ACT_CLIP 约束
    return {"Sx0": Sx0, "Sa1": sc(r1), "Sa2": sc(r2), "Sg": sc(g)}


def build_quant_params(model, Xcal):
    P = model.P
    sc = calibrate(model, Xcal)
    Sx0, Sa1, Sa2, Sg = sc["Sx0"], sc["Sa1"], sc["Sa2"], sc["Sg"]

    W1q, Sw1 = quantize_weights(P["W1"])
    W2q, Sw2 = quantize_weights(P["W2"])
    Wdq, Swd = quantize_weights(P["Wd"])

    b1q = np.round(P["b1"] / (Sx0 * Sw1)).astype(np.int32)
    b2q = np.round(P["b2"] / (Sa1 * Sw2)).astype(np.int32)
    bdq = np.round(P["bd"] / (Sg * Swd)).astype(np.int32)

    m1 = real_to_mult_shift(Sx0 * Sw1 / Sa1)
    m2 = real_to_mult_shift(Sa1 * Sw2 / Sa2)
    mg = real_to_mult_shift(Sa2 / (C.L2_LEN * Sg))

    return {
        "Sx0": Sx0, "Sa1": Sa1, "Sa2": Sa2, "Sg": Sg,
        "Sw1": Sw1, "Sw2": Sw2, "Swd": Swd,
        "W1q": W1q, "b1q": b1q, "m1_mult": m1[0], "m1_shift": m1[1],
        "W2q": W2q, "b2q": b2q, "m2_mult": m2[0], "m2_shift": m2[1],
        "mg_mult": mg[0], "mg_shift": mg[1],
        "Wdq": Wdq, "bdq": bdq,
    }


# ---------- 与 C 逐位一致的 int8 前向 ----------
def _conv1d_int(xq, Wq, bq, stride, mult, rshift, do_relu):
    # xq:(N,Cin,L) int; Wq:(Cout,Cin,K); 输出 int8 (N,Cout,outL)
    N, Cin, L = xq.shape
    Cout, _, K = Wq.shape
    outL = (L - K) // stride + 1
    xq = xq.astype(np.int64)
    Wm = Wq.reshape(Cout, Cin * K).astype(np.int64)
    cols = np.empty((N, Cin, K, outL), np.int64)
    for j in range(K):
        cols[:, :, j, :] = xq[:, :, j: j + stride * outL: stride]
    cols = cols.reshape(N, Cin * K, outL)
    acc = np.einsum("oc,ncl->nol", Wm, cols) + bq.astype(np.int64)[None, :, None]
    yq = rdpot(acc * np.int64(mult), rshift)
    lo = 0 if do_relu else -127
    return np.clip(yq, lo, 127).astype(np.int64)


def quant_infer(qp, xq):
    """xq:(N,1,L) int8 -> logits int32 (N,NUM_CLASSES)，与 C 引擎逐位一致。"""
    r1 = _conv1d_int(xq, qp["W1q"], qp["b1q"], C.C1_STRIDE, qp["m1_mult"], qp["m1_shift"], True)
    r2 = _conv1d_int(r1, qp["W2q"], qp["b2q"], C.C2_STRIDE, qp["m2_mult"], qp["m2_shift"], True)
    # GAP: 对每个通道求和(int64) -> requant 到 int8
    s = r2.sum(axis=2)                                   # (N,Cout)
    gq = rdpot(s * np.int64(qp["mg_mult"]), qp["mg_shift"])
    gq = np.clip(gq, -127, 127).astype(np.int64)
    # Dense -> logits int32（不再 requant，argmax 共用同一定标）
    Wd = qp["Wdq"].astype(np.int64)                     # (F,O)
    logits = gq @ Wd + qp["bdq"].astype(np.int64)[None, :]
    return logits.astype(np.int64)


def quantize_input(qp, Xf):
    """float 归一化窗 -> int8（设备端 preproc 做同样的事）。"""
    xq = np.round(Xf / qp["Sx0"])
    return np.clip(xq, -127, 127).astype(np.int8)
