"""纯 NumPy 实现的 1D-CNN：训练用 float32，结构与设备端 int8 引擎一一对应。

结构:  输入(1 x INPUT_LEN)
       -> Conv1d(C1) -> ReLU
       -> Conv1d(C2) -> ReLU
       -> GlobalAvgPool
       -> Dense(NUM_CLASSES)  (logits)
"""
import numpy as np
import config as C


# ---------- 基本算子 ----------
def im2col(x, k, s):
    # x: (N, Cin, L) -> cols: (N, Cin*k, out_L)
    N, Cin, L = x.shape
    out_L = (L - k) // s + 1
    cols = np.empty((N, Cin, k, out_L), dtype=x.dtype)
    for j in range(k):
        cols[:, :, j, :] = x[:, :, j: j + s * out_L: s]
    return cols.reshape(N, Cin * k, out_L), out_L


def conv1d_forward(x, W, b, s):
    # x:(N,Cin,L)  W:(Cout,Cin,k)  b:(Cout,)
    N, Cin, L = x.shape
    Cout, _, k = W.shape
    cols, out_L = im2col(x, k, s)                 # (N, Cin*k, out_L)
    Wm = W.reshape(Cout, Cin * k)                 # (Cout, Cin*k)
    out = np.einsum("oc,ncl->nol", Wm, cols) + b[None, :, None]
    cache = (x.shape, W, s, k, cols)
    return out, cache


def conv1d_backward(d_out, cache):
    x_shape, W, s, k, cols = cache
    N, Cin, L = x_shape
    Cout = W.shape[0]
    Wm = W.reshape(Cout, Cin * k)
    dWm = np.einsum("nol,ncl->oc", d_out, cols)
    db = d_out.sum(axis=(0, 2))
    dcols = np.einsum("oc,nol->ncl", Wm, d_out)   # (N, Cin*k, out_L)
    out_L = d_out.shape[2]
    dcols = dcols.reshape(N, Cin, k, out_L)
    dx = np.zeros((N, Cin, L), dtype=d_out.dtype)
    for j in range(k):
        dx[:, :, j: j + s * out_L: s] += dcols[:, :, j, :]
    return dx, dWm.reshape(W.shape), db


def relu_forward(x):
    return np.maximum(x, 0.0), (x > 0)


def relu_backward(d, mask):
    return d * mask


def gap_forward(x):           # x:(N,C,L) -> (N,C)
    return x.mean(axis=2), x.shape


def gap_backward(d, shape):   # d:(N,C)
    N, Cc, L = shape
    return np.repeat(d[:, :, None], L, axis=2) / L


def dense_forward(x, W, b):   # x:(N,F) W:(F,O) b:(O,)
    return x @ W + b, (x, W)


def dense_backward(d, cache):
    x, W = cache
    return d @ W.T, x.T @ d, d.sum(axis=0)


def softmax_xent(logits, y):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    p = e / e.sum(axis=1, keepdims=True)
    N = logits.shape[0]
    loss = -np.log(p[np.arange(N), y] + 1e-12).mean()
    dlogits = p.copy()
    dlogits[np.arange(N), y] -= 1.0
    dlogits /= N
    return loss, dlogits


# ---------- 模型 ----------
class CNN:
    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)

        def he(shape, fan_in):
            return (rng.standard_normal(shape) * np.sqrt(2.0 / fan_in)).astype(np.float32)

        self.P = {
            "W1": he((C.C1_FILTERS, 1, C.C1_KERNEL), C.C1_KERNEL),
            "b1": np.zeros(C.C1_FILTERS, np.float32),
            "W2": he((C.C2_FILTERS, C.C1_FILTERS, C.C2_KERNEL), C.C1_FILTERS * C.C2_KERNEL),
            "b2": np.zeros(C.C2_FILTERS, np.float32),
            "Wd": he((C.C2_FILTERS, C.NUM_CLASSES), C.C2_FILTERS),
            "bd": np.zeros(C.NUM_CLASSES, np.float32),
        }
        self._init_adam()

    def _init_adam(self):
        self.m = {k: np.zeros_like(v) for k, v in self.P.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.P.items()}
        self.t = 0

    def forward(self, x, train=True):
        P = self.P
        a1, c1 = conv1d_forward(x, P["W1"], P["b1"], C.C1_STRIDE)
        r1, m1 = relu_forward(a1)
        a2, c2 = conv1d_forward(r1, P["W2"], P["b2"], C.C2_STRIDE)
        r2, m2 = relu_forward(a2)
        g, gs = gap_forward(r2)
        logits, dc = dense_forward(g, P["Wd"], P["bd"])
        self._cache = (c1, m1, c2, m2, gs, dc)
        return logits

    def backward(self, dlogits):
        c1, m1, c2, m2, gs, dc = self._cache
        dg, dWd, dbd = dense_backward(dlogits, dc)
        dr2 = gap_backward(dg, gs)
        da2 = relu_backward(dr2, m2)
        dr1, dW2, db2 = conv1d_backward(da2, c2)
        da1 = relu_backward(dr1, m1)
        _, dW1, db1 = conv1d_backward(da1, c1)
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "Wd": dWd, "bd": dbd}

    def step(self, grads, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for k in self.P:
            self.m[k] = b1 * self.m[k] + (1 - b1) * grads[k]
            self.v[k] = b2 * self.v[k] + (1 - b2) * grads[k] ** 2
            mhat = self.m[k] / (1 - b1 ** self.t)
            vhat = self.v[k] / (1 - b2 ** self.t)
            self.P[k] -= lr * mhat / (np.sqrt(vhat) + eps)

    def predict(self, x):
        return self.forward(x, train=False).argmax(axis=1)
