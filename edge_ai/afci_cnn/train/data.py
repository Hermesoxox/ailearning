"""数据加载、切窗、归一化，以及用于自检的合成数据生成。"""
import os
import glob
import numpy as np
import config as C


ARC_KW = ["arc", "fault", "弧", "拉弧", "故障"]
NRM_KW = ["normal", "good", "正常", "负载"]   # 刻意不含英文 'load'，避开 Downloads 路径


def _label_from_path(p):
    s = p.lower()
    is_arc = any(k.lower() in s for k in ARC_KW)
    is_nrm = any(k.lower() in s for k in NRM_KW)
    if is_arc and not is_nrm:
        return 1
    if is_nrm and not is_arc:
        return 0
    if is_arc and is_nrm:                 # 都命中：取更靠近文件名的
        return 1 if max(s.rfind(k.lower()) for k in ARC_KW) >= \
                    max(s.rfind(k.lower()) for k in NRM_KW) else 0
    return None


def _material_from_path(p):
    s = p.lower()
    if "钨" in s or "tungsten" in s:
        return "tungsten"
    if "铜" in s or "copper" in s:
        return "copper"
    return "unknown"


def _read_csv(path):
    """稳健读取：跳过表头、兼容逗号/空白分隔、自动选信号列（含时间列则忽略它）。"""
    try:
        M = np.genfromtxt(path, delimiter=None, comments=None)
    except Exception:
        M = None
    if M is None or M.size == 0 or np.all(np.isnan(M)):
        M = np.genfromtxt(path, delimiter=",")
    M = np.atleast_2d(M)
    if M.shape[0] == 1 and M.shape[1] > 1:
        M = M.T
    M = M[~np.all(np.isnan(M), axis=1)]
    if M.size == 0:
        raise ValueError("空文件或无法解析: %s" % path)
    if M.ndim == 1:
        return M.astype(np.float32)
    # 多列：若第一列单调递增视为时间列；信号取方差最大的列
    cols = M
    c0 = cols[:, 0]
    if cols.shape[1] >= 2 and np.all(np.diff(c0) > 0):
        cols = cols[:, 1:]
    k = int(np.nanargmax(np.nanvar(cols, axis=0)))
    return cols[:, k].astype(np.float32)


def normalize_window(w):
    """与设备端 afci_preproc.c 完全一致的归一化。"""
    w = w.astype(np.float32)
    w = w - w.mean()
    if C.NORM == "meanstd":
        s = w.std()
        w = w / (s + C.NORM_EPS)
    return w.astype(np.float32)


def windows_from_signal(x, step=None):
    L = C.INPUT_LEN
    if step is None:
        step = L                       # 不重叠
    n = (len(x) - L) // step + 1
    if n <= 0:
        return np.empty((0, L), np.float32)
    out = np.empty((n, L), np.float32)
    for i in range(n):
        out[i] = normalize_window(x[i * step: i * step + L])
    return out


def load_folder(root, step=None, verbose=True):
    """递归读取 root 下所有 csv/txt -> (X[N,1,L], y[N], groups[N], materials[N])"""
    files = []
    for ext in ("*.csv", "*.txt"):
        files += glob.glob(os.path.join(root, "**", ext), recursive=True)
    X, y, g, mat = [], [], [], []
    for gi, f in enumerate(sorted(files)):
        lab = _label_from_path(f)
        if lab is None:
            if verbose:
                print("  [跳过] 无法判定 arc/normal:", os.path.relpath(f, root))
            continue
        try:
            sig = _read_csv(f)
        except Exception as e:
            print("  [读取失败]", f, e)
            continue
        W = windows_from_signal(sig, step)
        if len(W) == 0:
            continue
        X.append(W)
        y.append(np.full(len(W), lab, np.int64))
        g.append(np.full(len(W), gi, np.int64))
        mat += [_material_from_path(f)] * len(W)
    if not X:
        raise RuntimeError("在 %s 下没有可用样本，请检查路径/命名/格式。" % root)
    X = np.concatenate(X)[:, None, :]      # (N,1,L)
    return X, np.concatenate(y), np.concatenate(g), np.array(mat)


# ---------------- 合成数据（自检用，无需真实数据）----------------
def make_synthetic(n_per_class=400, fs=None, seed=0):
    rng = np.random.default_rng(seed)
    fs = fs or C.DEFAULT_FS
    L = C.INPUT_LEN
    f0 = C.MAINS_FREQ
    t = np.arange(L) / fs
    X, y = [], []
    for _ in range(n_per_class):
        amp = rng.uniform(0.5, 2.0)                      # 不同负载幅值
        ph = rng.uniform(0, 2 * np.pi)
        base = amp * np.sin(2 * np.pi * f0 * t + ph)
        # normal
        xn = base + 0.02 * amp * rng.standard_normal(L)
        X.append(normalize_window(xn)); y.append(0)
        # arc：过零平肩 + 随机高频毛刺簇
        xa = base.copy()
        xa[np.abs(base) < 0.15 * amp] *= 0.3
        for _ in range(rng.integers(3, 8)):
            p = rng.integers(0, L - 10)
            ln = rng.integers(3, 12)
            idx = np.arange(p, min(L, p + ln))
            xa[idx] += amp * (0.5 + rng.random()) * np.sin(2 * np.pi * 0.15 * fs * t[idx]) \
                * np.exp(-(idx - p) / ln)
        xa += 0.03 * amp * rng.standard_normal(L)
        X.append(normalize_window(xa)); y.append(1)
    X = np.array(X, np.float32)[:, None, :]
    return X, np.array(y, np.int64)
